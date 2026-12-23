# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Fail-closed consumer of the unrolled task-major scan RV projection.

The symbolic windows are supplied by the instruction decoder. One FP32
score row belongs to one lane. Only its column displacement is linear.
Use inspect_artifact with independently frozen build inputs and reachable
writes for artifact admission. inspect_split alone is a local check.
"""
from dataclasses import dataclass
import hashlib
import json
import re

_LANE = 1 << 18
_MASK = (1 << 48) - 1
_F16, _F32, _FREE, _GM = 0x1000, 0x2000, 0x2030, 0x1010
_FULL = (1, 64, 1, 64)
_ROW = (1, 1, 1, 64)
_COLUMN = (1, 64, 1, 1)
_READ, _CAST, _MUL, _BC = (224, 32), (170, 44), (169, 40), (174, 44)
_ADD, _MOVE, _NT = (169, 32), (170, 56), (165, 60)
_EXP = [(169, 60), _MOVE, _MUL, _CAST, _MUL, (169, 36), (170, 40),
        (168, 56), (168, 52), (168, 33), (172, 96), _MUL]

# Fixed RV fexp expansion in the unrolled scan lowering (PPL 1.7.122).
# Compare scalar values at their actual uses. Register allocation may change.
# A different expansion needs an independently checked profile.
_EXP_MODES_V8 = (
    (0, 0), (0, 0), (0, 0), (3, 1), (0, 0), (0, 0),
    (1, 0), (0, 0), (0, 0), (1, 2), (1, 2), (0, 0),
)
_EXP_RHS_V8 = (
    (0, 0x20000000FA831265), (2, 0x200000003FB8AA3B),
    (4, 0x200000003F317218), (7, 0x180000000000007F),
    (8, 0x180000000000FF81), (9, 0x280000000000007F),
)
_EXP_SHIFT_V8 = 0x2800000000000017

_PREFIX = ([_READ]*7 + [_CAST]*5 + [_READ, _CAST] + _EXP +
           [_NT, _MUL, _BC, (169, 36)] + _EXP + [_MUL, _BC, _MUL])
_TAIL = [_BC, _MUL, _ADD, _ADD, _CAST, (225, 40)]
_FIELDS = {base + 128*r: (r, field) for r in range(8, 32)
           for field, base in enumerate((0xe00c05b, 0xe30c05b, 0xe50c05b, 0xe40c05b))}
_FIELDS.update({base: (32, j) for j, base in enumerate(
    (0xe20c05b, 0xe60c05b, 0xe80c05b, 0xe70c05b))})
_SCALAR = {0xe10c05b + 128*i: i for i in range(8)}


def _check(test, reason):
    if not test:
        raise ValueError(reason)


@dataclass(frozen=True)
class _View:
    tag: int
    base: int
    shape: tuple
    strides: tuple
    definition: int

    def require(self, tag, shape, base=None):
        _check((self.tag, self.shape) == (tag, shape), "view type or shape")
        if base is not None:
            _check(self.base == base, "view origin")
        if tag in (_F16, _F32):
            _check(self.base % 64 == 0 and self.base + shape[3]*(tag >> 11) <= _LANE,
                   "unaligned, nonzero channel or out of lane")
        return self

    def same(self, other):
        _check((self.tag, self.base, self.shape) == (other.tag, other.base, other.shape),
               "value generation")
        return self


def _distinct(*views):
    spans = sorted((v.base, v.base + v.shape[3]*(v.tag >> 11)) for v in views)
    _check(all(b <= c for (_, b), (c, _) in zip(spans, spans[1:])), "live overlap")


@dataclass(frozen=True)
class _Event:
    pos: int
    kind: tuple
    dst: object
    left: object
    right: object
    global_view: object
    mode: tuple
    extra_scalar: object = None


def _decode(rows):
    regs, last, scalars, modes = {}, {}, {}, {}

    def operand(i):
        if i < 8:
            return scalars.get(i)
        _check((i, 0) in regs and (i, 1) in regs, "undefined descriptor")
        b, d = regs[i, 0], regs[i, 1]
        return _View(b >> 48, b & _MASK, tuple(d >> j & 65535 for j in (48, 32, 16, 0)),
                     (regs.get((i, 2)), regs.get((i, 3))), last[i, 0])

    for pos, (word, value) in enumerate(rows):
        _check(type(word) is int and 0 <= word < 1 << 64, "instruction")
        if word >> 52:
            _check(value is None, "unexpected instruction operand")
            group, op = word >> 52, word >> 20 & 255
            dst, left, right = (word >> s & 31 for s in (47, 39, 7))
            fixed = word & ~((31 << 47) | (31 << 39) | (31 << 7))
            extra_scalar = None
            if (group, op) == (168, 33):
                extra_scalar = scalars.get((word >> 15) & 7)
                fixed &= ~(7 << 15)  # scalar selector
            _check(fixed == ((group << 52) | (op << 20) | 0x305b0000305b |
                             (0x8000 if group == 224 else 0)), "instruction format")
            yield _Event(pos, (group, op), operand(dst), operand(left), operand(right),
                         operand(32) if group in (224, 225) else None,
                         (modes.get(0xa50c05b), modes.get(0xa00c05b)), extra_scalar)
            continue
        if word == 0xe90405b:
            _check(value is None, "control")
            continue
        _check(type(value) is int and 0 <= value < 1 << 64, "unknown register value")
        if word in _FIELDS:
            key = _FIELDS[word]
            last[key], regs[key] = pos, value
        elif word in _SCALAR:
            scalars[_SCALAR[word]] = value
        elif word in (0xa50c05b, 0xa00c05b):
            modes[word] = value
        else:
            _check((word, value) in ((0xa40c05b, (1 << 64)-1), (0xeb0c45b, 0)),
                   "unknown configuration")


def _live(seq, first, end):
    # Compact views start at lane zero. For fixed unit N/H the first
    # common lane suffices to detect intersection of two full writes.
    v = seq[first].dst
    limit = v.base + v.shape[3] * (4 if v.tag in (_F32, 0x2800) else 2)
    for event in seq[first+1:end]:
        w = event.dst
        if w.tag == _FREE:
            # The separately verified causal suffix is one lane only.
            lane, addr = divmod(w.base, _LANE)
            if lane >= v.shape[1]:
                continue
        else:
            addr = w.base
        size = w.shape[3] * (2 if w.tag in (_F16, 0x1800) else 4)
        _check(limit <= addr or addr+size <= v.base, "overwritten value")


def _check_exp_profile(seq):
    _check([e.kind for e in seq] == _EXP, "unsupported RV exp expansion")
    _check(tuple(e.mode for e in seq) == _EXP_MODES_V8, "v8 exp mode at use")
    for i, expected in _EXP_RHS_V8:
        _check(seq[i].right == expected, "v8 exp scalar at use")
    _check(seq[9].extra_scalar == _EXP_SHIFT_V8, "v8 exp auxiliary scalar at use")


def _exp_chain(events, start, parent, shape):
    seq = events[start:start+len(_EXP)]
    _check_exp_profile(seq)
    seq[0].left.same(events[parent].dst)
    for j, op in enumerate(seq):
        tag = 0x1800 if j in (6, 7, 8) else (0x2800 if j == 9 else _F32)
        op.dst.require(tag, shape)
    for source, target in ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5),
                           (3, 6), (6, 7), (7, 8), (8, 9), (5, 10), (10, 11)):
        seq[target].left.same(seq[source].dst)
        _live(seq, source, target)
    seq[5].right.same(seq[4].dst)
    seq[10].right.require(_F32, (1, 64, 1, 10))
    seq[11].right.require(_F32, shape, seq[9].dst.base)
    _live(seq, 9, 11)


def _check_mask(producer, row, v, scalar, generation):
    # Row 63 has an empty upper suffix and needs no update.
    _check(0 <= row < 63, "mask row")
    v.require(_FREE, (1, 1, 1, 63-row))
    lane, local = divmod(v.base, _LANE)
    _check(lane == row and local == producer.base + 4*(row+1)
           and local + 4*v.shape[3] == producer.base + 256, "causal mask span")
    _check(v.strides == ((64 << 32)+64, (64 << 32)+1)
           and scalar == _F32 << 48 and v.definition > generation, "mask stride or zero")


def _check_slice(producer, src, offset, step):
    producer.require(_F32, _FULL)
    src.require(_F32, (1, 64, 1, step))
    _check(0 <= offset < 64 and offset % step == 0 and src.base == producer.base + 4*offset
           and src.base+4*step <= producer.base+256, "coefficient slice outside its producer")


def _origin(events, task, x_base, step, allocation):
    # Only this chain can define coef. Cast sources are deliberately absent.
    shapes = [_FULL, _FULL, _ROW, _ROW, (1, 64, 1, 128),
              (1, 64, 1, 128), (1, 1, 1, 1), _COLUMN]
    inputs = []
    for j, event in enumerate(events[:7] + [events[12]]):
        idx = j if j < 7 else 3
        shape = shapes[j]
        base = x_base + ((idx-1) << 28) + task * 2 * shape[1] * shape[3]
        event.global_view.require(_GM, shape, base)
        inputs.append(event.dst.require(_F16, shape))
    for i, src in enumerate((1, 0, 2, 3, 6, 7)):
        event = events[7+i if i < 5 else 13]
        event.left.same(inputs[src])
        event.dst.require(_F32, shapes[src])
    _exp_chain(events, 14, 13, _COLUMN)
    _exp_chain(events, 30, 29, _FULL)
    for a, b in ((0, 8), (1, 7), (2, 9), (3, 10), (4, 26), (5, 26), (6, 11),
                 (7, len(events)-5), (8, 42), (9, 43), (10, 28), (11, len(events)-6),
                 (13, 29), (25, 27), (27, len(events)-4), (42, 44)):
        _live(events, a, b)
    history, decay, broadcast, diff = events[26:30]
    _check(all(e.mode == (0, 0) for e in events[26:30] + events[41:108]),
           "production arithmetic mode")
    history.left.same(inputs[4])
    history.right.same(inputs[5])
    decay.left.same(history.dst.require(_F32, _FULL))
    decay.right.require(_FREE, _FULL, events[25].dst.base)
    broadcast.left.same(events[10].dst)
    broadcast.dst.require(_F32, _FULL)
    diff.left.require(_FREE, _FULL, events[13].dst.base)
    diff.right.require(_FREE, _FULL, broadcast.dst.base)
    _check(decay.right.strides == diff.left.strides == ((16 << 32)+16, 1 << 32)
           and diff.right.strides == (64 << 32, (64 << 32)+1), "decay stride")
    events[30].left.same(diff.dst.require(_F32, _FULL))
    exponential, score, dt, product = events[41:45]
    score.left.same(exponential.dst.require(_F32, _FULL))
    score.right.same(events[8].dst)
    dt.left.same(events[9].dst)
    product.left.same(score.dst.require(_F32, _FULL))
    product.right.require(_FREE, _FULL, dt.dst.require(_F32, _FULL).base)
    _check(product.right.strides == (64 << 32, (64 << 32) + 1), "dt broadcast stride")
    origin = product.dst.require(_F32, _FULL).base
    # In the split-only legacy layout the full cb conversion slot is recycled.
    # A different allocation requires a separate post-allocation witness.
    if allocation is None:
        _check(step < 64 and origin == events[8].dst.base, "unwitnessed allocation")
    else:
        _check(type(allocation) is int and origin == allocation, "producer placement")
    _distinct(product.dst, events[7].dst, decay.dst.require(_F32, _FULL), events[11].dst)
    for row, mask in enumerate(events[45:108]):
        _check_mask(product.dst, row, mask.dst, mask.left, product.pos)
    return product.dst


def _inspect(rows, tasks, step, x_base, *, allocation=None):
    """Check compact slices and their full definition on each task path."""
    _check(type(step) is int and step in (16, 32, 64) and tasks
           and all(type(t) is int and 0 <= t < 2048 for t in tasks)
           and len(set(tasks)) == len(tasks), "geometry")
    _check(type(x_base) is int and x_base >= 1 << 28 and x_base % 128 == 0
           and x_base + (7 << 28) <= 1 << 48, "symbolic input windows")
    all_events = list(_decode(rows))
    per_task = _PREFIX + [_MOVE]*63
    for offset in range(0, 64, step):
        per_task += [_CAST] + ([_READ] if step < 64 else []) + [(165, 100 if offset else 56)]
    per_task += _TAIL
    _check([v.kind for v in all_events] == per_task*len(tasks), "generation or K schedule")
    products = []
    for number, task in enumerate(tasks):
        seq = all_events[number*len(per_task):(number+1)*len(per_task)]
        _check(all(isinstance(x.dst, _View) for x in seq[:-1]), "unknown destination")
        origin = _origin(seq, task, x_base, step, allocation)
        cursor, acc = 108, None
        prior = seq[cursor-1].pos
        for offset in range(0, 64, step):
            cast = seq[cursor]
            cursor += 1
            shape = (1, 64, 1, step)
            src = cast.left.require(_F32, shape)
            _check_slice(origin, src, offset, step)
            _check(src.definition > prior if step < 64 else src.definition == origin.definition,
                   "stale coefficient descriptor")
            left = cast.dst.require(_F16, shape)
            _check(cast.mode == (0, 1), "narrow conversion mode")
            if step < 64:
                load = seq[cursor]
                cursor += 1
                load.global_view.require(_GM, (1, step, 1, 64), x_base+128*(64*task+offset))
                right = load.dst.require(_F16, (1, step, 1, 64))
            else:
                right = seq[1].dst
            nn = seq[cursor]
            cursor += 1
            _check(nn.mode == (0, 0), "matrix arithmetic mode")
            if step == 64:
                _live(seq, 1, cursor-1)
            nn.left.same(left)
            nn.right.same(right)
            if acc is None:
                acc = nn.dst.require(_F32, _FULL)
            nn.dst.same(acc)
            live = [seq[7].dst, seq[27].dst, seq[11].dst, left, right]
            if step < 64:
                _distinct(origin, *live, acc)
            else:
                _distinct(*live, acc)
                _distinct(origin, *live)
            products.append([task, offset, left.base, right.base, acc.base])
            prior = nn.pos
        bc, res, add, combine, cast, store = seq[cursor:]
        _check(all(e.mode == (0, 0) for e in (bc, res, add, combine))
               and cast.mode == (0, 1), "result arithmetic mode")
        bc.left.same(seq[11].dst)
        bc.dst.require(_F32, _COLUMN)
        res.left.same(seq[7].dst)
        res.right.require(_FREE, _FULL, bc.dst.base)
        _check(res.right.strides == (16 << 32, 1 << 32), "residual broadcast")
        _live(seq, cursor-1, cursor+2)
        _live(seq, cursor+1, cursor+3)
        add.left.same(seq[27].dst)
        add.right.same(acc)
        combine.left.same(add.dst.require(_F32, _FULL))
        combine.right.same(res.dst.require(_F32, _FULL))
        cast.left.same(combine.dst.require(_F32, _FULL))
        store.right.same(cast.dst.require(_F16, _FULL))
        store.global_view.require(_GM, _FULL, x_base+(6 << 28)+128+8192*task)
    return products


def inspect_split(rows, tasks, step, x_base, *, allocation=None):
    """Reject partial or malformed paths as well as wrong dataflow."""
    try:
        return _inspect(rows, tasks, step, x_base, allocation=allocation)
    except (AttributeError, TypeError, KeyError, IndexError) as exc:
        raise ValueError("malformed path or operand") from exc


def coefficient_placement(source):
    """Resolve the generated C descriptor just before the causal suffix loop."""
    literals = re.findall(r'int32_t\s+(\w+)\s*=\s*(\d+)\s*;', source)
    const = {v: int(n) for v, n in literals}
    _check(len(literals) == len(const), "ambiguous producer constants")
    matches = re.findall(r'rvt_fmul\((\w+),[^;]+;[^;]*?for\s*\(int32_t\s+\w+\s*=\s*'
                         r'\w+;\s*\w+\s*<\s*(\w+);', source)
    _check(len(matches) == 1 and const.get(matches[0][1]) == 63, "unresolved mask loop")
    target = matches[0][0]
    prefix = source[:source.rindex("rvt_fmul("+target+",")]
    writes = re.findall(r'RVT_CFGTR\('+re.escape(target)+r',([^;]+?)\);', prefix)
    _check(writes and "HW_ALIGN_LAYOUT" in writes[-1] and "TEEW_E32" in writes[-1],
           "unresolved producer layout")
    field = writes[-1].split(",")[-1].split()[0]
    _check(field in const, "unresolved placement")
    return const[field]


def inspect_artifact(rows, tasks, step, x_base, source, *, source_sha, projection_sha):
    """Expect independent pins from the build and the reachable ELF decoder."""
    _check(hashlib.sha256(source).hexdigest() == source_sha, "source binding")
    allocation = coefficient_placement(source.decode())
    result = inspect_split(rows, tasks, step, x_base, allocation=allocation)
    payload = json.dumps(rows, separators=(",", ":")).encode()
    _check(hashlib.sha256(payload).hexdigest() == projection_sha, "reachable image binding")
    return result
