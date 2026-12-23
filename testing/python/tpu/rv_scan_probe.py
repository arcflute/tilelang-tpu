# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""CPU-only slice identification for two standalone causal scan tasks.

The diagnostic is never included in lowering. Off-diagonal products and
duplicate pairs must leave distinct signatures even after half rounding.
"""
import itertools
import math
import struct

SIZES = (8192, 8192, 128, 128, 16384, 16384, 2)
HALF = struct.Struct('<e')
GUARD = HALF.pack(-777.) * 64


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def half(values):
    return b''.join(HALF.pack(x) for x in values)


def unpack(data):
    return [v for v, in struct.iter_unpack('<e', data)]


def guard(data, index):
    return bytes([37+index])*128 + data + bytes([241-index])*128


def inputs():
    """All eight task-major uploads, including both levels of guards."""
    cb, x = [], []
    for t in range(2):
        for r in range(64):
            for s in range(64):
                cb.append((1+2*t) if s == r else 0)
                x.append((1+t) if s == (r//16)*16+(r+t)%16 else 0)
    raw = [half(cb), half(x), half([1]*128)] + [bytes(2*n) for n in SIZES[3:]]
    raw.append(GUARD * 130)
    return [guard(b, i) for i, b in enumerate(raw)]


def _matrix(v, width):
    return [v[j:j+width] for j in range(0, len(v), width)]


def _f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def _dot(a, b):
    out = 0.
    for x, y in zip(a, b, strict=True):
        out = _f32(out + _f32(x*y))
    return out


def reference(payloads):
    """General FP32 scalar reference. Products and updates round separately."""
    cb, x, dt, da, c, prev, d = payloads
    cb, x, c, prev = (_matrix(v, w) for v, w in ((cb,64),(x,64),(c,128),(prev,128)))
    columns = list(zip(*x))
    for q in range(64):
        scale = _f32(math.exp(da[q]))
        weights = [_f32(_f32(cb[q][j]*dt[j])*_f32(math.exp(_f32(da[q]-da[j]))))
                   if j <= q else 0. for j in range(64)]
        for m in range(64):
            history = _f32(scale*_dot(c[q], prev[m]))
            yield _f32(_f32(history + _dot(weights, columns[m])) + _f32(x[q][m]*d[0]))


def task_inputs(frames, task):
    _require(task in (0, 1), "task index")
    return [unpack(buf[128+n*task:128+n*(task+1)]) for buf,n in zip(frames[:7], SIZES, strict=True)]


def output(frames):
    return guard(GUARD + b''.join(half(reference(task_inputs(frames, t))) for t in range(2)) + GUARD, 7)


def verify(sent, read, expected):
    _require(len(sent) == len(read) == 8, "frame count")
    for i, (src, dst, n) in enumerate(zip(sent, read, SIZES+(8320,), strict=True)):
        _require(len(src) == len(dst) == 2*n+256, "frame length")
        _require(src == guard(src[128:-128], i) and dst == guard(dst[128:-128], i), "guard")
        if i < 7:
            _require(src == dst, "input modified")
    _require(sent[7][128:-128] == GUARD*130, "initial sentinel")
    y = read[7]
    _require(y[128:256] == y[-256:-128] == GUARD, "inner guard")
    _require(all(math.isfinite(v) and v != -777 for v in unpack(y[256:-256])), "coverage")
    _require(y == expected, "bit mismatch")


def identify(payload, step, task):
    """Recover multiplicities, including zero counts. Validate every byte."""
    _require(step in (16, 32, 64) and task in (0, 1) and len(payload) == 8192, "extent")
    width, factor = 64//step, (1, 6)[task]
    counts = [[0]*width for _ in range(width)]
    direct = bytearray(len(payload))
    for i,j in itertools.product(range(width), repeat=2):
        pos = 2*((i*step)*64+j*step+task)
        n = HALF.unpack_from(payload, pos)[0]/factor
        _require(n.is_integer() and 0 <= n <= width, "multiplicity")
        counts[i][j] = int(n)
        for r in range(step):
            c = j*step + (r//16)*16 + (r+task)%16
            HALF.pack_into(direct, 2*((i*step+r)*64+c), factor*n)
    _require(sum(map(sum,counts)) == width and direct == payload, "signature")
    return counts


def enumerate_signatures(frames, step, task):
    """Build partial products from the actual inputs, independently of identify."""
    _require(step in (16,32,64), "step")
    cb, x, dt, da, c, prev, d = task_inputs(frames, task)
    _require(all(v == 1. for v in dt) and not any(da+c+prev+d), "diagnostic only")
    xcols = list(zip(*_matrix(x,64)))
    width = 64//step
    basis = []
    for i,j in itertools.product(range(width), repeat=2):
        values = {}
        for r in range(64):
            left = [cb[64*r+k] if k <= r else 0. for k in range(i*step,(i+1)*step)]
            for col, right in enumerate(xcols):
                v = _dot(left, right[j*step:(j+1)*step])
                if v:
                    values[64*r+col] = v
        basis.append(values)
    seen = set()
    for multiset in itertools.combinations_with_replacement(range(width*width),width):
        payload = bytearray(8192)
        for term in multiset:
            for pos,value in basis[term].items():
                v = HALF.unpack_from(payload,2*pos)[0]+value
                HALF.pack_into(payload,2*pos,v)
        matrix = identify(payload,step,task)
        decoded = tuple(k for k in range(width**2) for _ in range(matrix[k//width][k%width]))
        _require(decoded == multiset and decoded not in seen, "ambiguous pairing")
        seen.add(decoded)
        yield multiset, matrix, payload
