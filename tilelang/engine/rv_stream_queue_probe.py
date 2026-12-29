# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Bounded native test programs. No runtime or automatic application."""
from .rv_stream_plan import require
from .rv_stream_nt import _preamble, _wrapper
from .rv_contracts import digest
import re


class Burst:
    """SSA names for resident tensors and in-place FP32 reduction chains.

    The prelude reserves a fixed set of TRs. The GR for each transfer
    uses the corresponding input or output role of the NT lowering.
    All versions and positions are relative to one work item.
    """
    def __init__(self, ranks):
        require(type(ranks) is int and ranks in (1, 2, 4), 'work items')
        self.ranks = ranks
        self.events, self.slots, self.live = [], {}, {}
        self.fence = -1
        self.size = [0, 0, 0]
        self.tr = {}
        self.readers = {}

    def define(self, kind, key, shape, args=(), tr=None, **fields):
        require(len(shape) == 2 and all(type(n) is int and 0 < n < 65536
                                        and n % 64 == 0 for n in shape), 'local geometry')
        shape = list(shape)
        dtype = 'float32' if kind in ('nt', 'acc') else 'float16'
        info = dict(shape=shape, dtype=dtype)
        require(self.slots.setdefault(key, info) == info, 'retyped slot')
        if tr is None:
            tr = self.tr.get(key, 7+len(self.slots))
        require(type(tr) is int and 8 <= tr < 32, 'TR capacity')
        uses = [self.live[v] for v in args]
        if key in self.live:
            old = self.live[key]
            require((kind == 'acc' and args[-1] == key and self.tr[key] == tr)
                    or old < self.fence and self.readers[old] and
                    max(self.readers[old]) < self.fence, 'no release')
        for other, reg in list(self.tr.items()):
            if other != key and reg == tr:
                old = self.live[other]
                require(old < self.fence and self.readers[old]
                        and max(self.readers[old]) < self.fence and other not in args,
                        'descriptor collision')
                del self.live[other], self.tr[other]
        index = len(self.events)
        for v in uses:
            self.readers[v].append(index)
        self.tr[key] = tr
        self.live[key] = index
        self.readers[index] = []
        self.events.append(dict(op=kind, slot=key, shape=shape, tr=tr, deps=uses, **fields))

    def load(self, key, shape, port=0, *, tr=None, gr=None, start=None):
        require(port in (0, 1), 'input')
        gr = (32+port) if gr is None else gr
        require(gr in (32, 33, 35), 'input descriptor')
        offset = self.size[port] if start is None else start
        require(type(offset) is int and offset >= 0 and offset % 64 == 0, 'input offset')
        self.size[port] = max(self.size[port], offset+shape[0]*shape[1])
        self.define('read', key, shape, tr=tr, arg=port, gr=gr, start=offset)

    def nt(self, key, x, w, update=False, *, tr=None):
        h, k = self.slots[x]['shape']
        n, k2 = self.slots[w]['shape']
        require(k == k2 == 2048 and h in (128, 256) and n == 256 and
                all(self.slots[v]['dtype'] == 'float16' for v in (x, w)), 'resident NT')
        args = [x, w] + ([key] if update else [])
        self.define('acc' if update else 'nt', key, (h, n), args, tr=tr, k=k)

    def cast(self, key, acc, *, tr=None):
        require(self.slots[acc]['dtype'] == 'float32', 'cast after FP32')
        self.define('convert', key, self.slots[acc]['shape'], [acc], tr=tr)

    def store(self, key):
        require(self.slots[key]['dtype'] == 'float16', 'round before store')
        v = self.live[key]
        self.readers[v].append(len(self.events))
        h, w = self.slots[key]['shape']
        self.events.append(dict(op='write', slot=key, tr=self.tr[key], deps=[v],
                                shape=[h, w], arg=2, start=self.size[2], gr=34))
        self.size[2] += h*w

    def wait(self):
        require(len(self.events) > self.fence+1, 'empty wait')
        self.fence = len(self.events)
        self.events.append(dict(op='wait', deps=list(range(
            next((i+1 for i in range(self.fence-1, -1, -1)
                  if self.events[i]['op'] == 'wait'), 0), self.fence))))

    def finish(self):
        require(self.fence == len(self.events)-1 and all(self.readers.values())
                and min(self.size) > 0, 'unused data or missing final witness')
        return dict(schema=2, ranks=self.ranks, events=self.events, slots=self.slots,
                    elements=[n*self.ranks for n in self.size], execution_allowed=False)


def chains(height, chains, count, chunk, ranks=1):
    """Fully resident FP32 chains, preserving each reduction's order."""
    require(all(type(n) is int and n > 0 for n in (height, chains, count, chunk))
            and height in (128, 256) and chains in (1, 2, 4, 8)
            and count <= 128 and count % (chains*chunk) == 0, 'chain geometry')
    p = Burst(ranks)
    for i in range(min(chains, 4)):
        p.load(f'x{i}', (height, 2048))
    for i in range((chains+3)//4):
        p.load(f'w{i}', (256, 2048), 1)
    p.wait()
    for step in range(0, count//chains, chunk):
        for i in range(chains):
            for j in range(chunk):
                p.nt(f'a{i}', f'x{i%4}', f'w{i//4}', step+j > 0)
    for i in range(chains):
        p.cast(f'y{i}', f'a{i}')
    for i in range(chains):
        p.store(f'y{i}')
    p.wait()
    return p.finish()


def position(kind, k, length, *, ranks=1, dependent=False):
    """Insert one independent engine issue without draining a burst."""
    require(kind in ('load', 'store', 'matrix') and type(k) is int and 0 <= k <= 8
            and length in (256, 512, 1024, 2048), 'burst domain')
    require(not dependent or kind == 'load', 'RAW domain')
    p = Burst(ranks)
    n = 8 if kind == 'matrix' else 1
    for i in range(min(n, 4)):
        p.load(f'x{i}', (128, 2048))
    if not dependent:
        for i in range((n+3)//4):
            p.load(f'w{i}', (256, 2048), 1)
    def load(i):
        p.load(f'd{i}', (64, length), tr=22+i, start=i*64*length+min(n, 4)*128*2048)
    if kind == 'store':
        for i in range(8):
            load(i)
    p.wait()
    if dependent:
        p.load('w0', (256, 2048), 1)
    for i in range(9):
        if i == k:
            if kind == 'matrix':
                load(0)
            else:
                p.nt('a0', 'x0', 'w0', tr=14)
        if i < 8:
            if kind == 'matrix':
                p.nt(f'a{i}', f'x{i%4}', f'w{i//4}', tr=14+i)
            elif kind == 'load':
                load(i)
            else:
                p.store(f'd{i}')
    p.wait()
    if kind != 'store':
        for i in range(1 if kind == 'matrix' else 8):
            p.store(f'd{i}')
    for i in range(n):
        # Recycle the conversion destination only after the previous store drains.
        p.cast('cast', f'a{i}', tr=30)
        p.store('cast')
        p.wait()
    return p.finish()


def lower(full, spec, entry, *, bank_gap=()):
    """Construct a rank-serial allocation image, replay it, then emit both targets."""
    from tvm import ir, tir, transform
    from .phase import AssignTPUAddresses
    from .rv_shadow_storage import _problem
    require(spec['schema'] == 2 and spec['execution_allowed'] is False
            and re.fullmatch('[a-z][a-z0-9]{3,20}', entry), 'test interface')
    validate(spec)
    require(set(bank_gap) <= set(spec['slots']), 'unknown padding')
    gv, = full.functions
    orig = full[gv]
    target = orig.attrs['target']
    require(target.kind.name == 'tpu' and str(target.attrs['mcpu']) == 'bm1690e'
            and str(target.attrs['tpu-programming-model']) == 'rv'
            and bool(orig.attrs['tir.noalias']) and len(orig.params) == 3, 'target')
    import math
    names = ['X', 'W', 'Y']
    arrays = [tir.decl_buffer((n,), 'float16', name=name)
              for n, name in zip(spec['elements'], names)]
    rank = tir.Var('rank', 'int32')
    local = {}
    for key, value in spec['slots'].items():
        ptr = tir.Var(key, ir.PointerType(ir.PrimType(value['dtype']), 'shared.dyn'))
        local[key] = tir.decl_buffer(value['shape'], value['dtype'], name=key, data=ptr)
    def region(b, mode, start=None, count=None):
        coords, dims = ([0, 0], list(b.shape)) if start is None else ([start], [count])
        return tir.Call('handle', ir.Op.get('tl.region'), [
            tir.BufferLoad(b, coords), tir.const(mode, 'int32'),
            *[tir.const(int(n), 'int32') for n in dims]])
    stmts = []
    for e in spec['events']:
        kind = e['op']
        if kind == 'wait':
            stmts.append(tir.Evaluate(tir.call_extern('handle', 'rvt_sync_i', 0)))
            continue
        buf = local[e['slot']]
        if kind in ('read', 'write'):
            a = e['arg']
            n = math.prod(e['shape'])
            off = rank*(spec['elements'][a]//spec['ranks']) + e['start']
            g = region(arrays[a], 1 if kind == 'read' else 2, off, n)
            args = ['tl.tpu.copy', g, region(buf, 2)] if kind == 'read' else [
                'tl.tpu.copy', region(buf, 1), g]
        else:
            src = [region(local[spec['events'][i]['slot']], 1) for i in e['deps']]
            if kind == 'convert':
                args = ['tl.tpu.copy', src[0], region(buf, 2)]
            else:
                args = ['tl.tpu.gemm', *src[:2], region(buf, 3 if kind == 'acc' else 2),
                        0, 1, *e['shape'], e['k'], tir.const(kind == 'acc', 'bool')]
        stmts.append(tir.Evaluate(tir.call_extern('handle', *args)))
    if spec.get('stagger'):
        head = tir.IfThenElse(rank % 2 == 0, tir.SeqStmt(stmts[:2]),
                              tir.SeqStmt(stmts[1::-1]))
        stmts = [head, *stmts[2:]]
    body = tir.For(rank, 0, spec['ranks'], 0, tir.SeqStmt(stmts))
    for buf in reversed(list(local.values())):
        body = tir.Allocate(buf.data, buf.dtype, buf.shape, tir.const(True, 'bool'),
                            tir.DeclBuffer(buf, body))
    fn = tir.PrimFunc([b.data for b in arrays], body,
                      buffer_map={b.data: b for b in arrays})
    for attr in ('target', 'tir.noalias', 'global_symbol'):
        fn = fn.with_attr(attr, orig.attrs[attr])
    scheduled = ir.IRModule({gv: fn}, attrs=full.attrs)
    with transform.PassContext(config={'tl.AddressAssignEmitProblem': True}):
        problem = _problem(AssignTPUAddresses(scheduled, target))
    require(len(local) <= 24 and {b['name'] for b in problem['buffers']} == set(local),
            'live tensor capacity')
    offsets = {}
    end = 0
    for key in local:
        s = spec['slots'][key]
        b, = [b for b in problem['buffers'] if b['name'] == key]
        require(b['size'] == math.prod(s['shape'])//64*(4 if s['dtype'] == 'float32' else 2),
                'lane size')
        a = problem['bank_size'] if key in bank_gap else problem['alignment']
        end = (end+a-1)//a*a
        offsets[key] = end
        end += b['size']
    require(end <= problem['capacity'], 'probe footprint')
    config = {'tl.AddressAssignEmitProblem': True, 'tl.AddressAssignPolicy': 'replay',
              'tl.AddressAssignReplayAddresses': ','.join(str(offsets[x['name']])
                                                         for x in problem['buffers'])}
    with transform.PassContext(config=config):
        placed = AssignTPUAddresses(scheduled, target)
    require(_problem(placed) == problem and all(
        int(placed[gv].attrs['tilelang.tpu.lmem.address.'+k]) == a for k, a in offsets.items()),
        'probe address replay')
    record = dict(spec, addresses=offsets, problem=problem, tail=end, digest=digest(spec))
    return record, placed, {d: emit(record, entry, d) for d in ('model', 'board')}


def emit(spec, entry, domain):
    require(re.fullmatch('[a-z][a-z0-9]{3,20}', entry) and
            spec['execution_allowed'] is False and spec['schema'] == 2, 'bounded test only')
    lines = _preamble(entry, domain, spec['ranks'], guard_single=True)
    head = len(lines)
    for i, e in enumerate(spec['events']):
        if i == 1:
            split = len(lines)
        if i == 2 and spec.get('stagger'):
            first, second = lines[head:split], lines[split:]
            lines[head:] = ['  if ((r & 1) == 0) {', *first, *second,
                            '  } else {', *second, *first, '  }']
        kind = e['op']
        if kind == 'wait':
            lines.append('  rvt_sync_i(0xdeadbeef, 0);')
            continue
        r = e['tr']
        h, w = e['shape']
        if kind not in ('acc', 'write'):
            bits = 32 if kind == 'nt' else 16
            addr = spec['addresses'][e['slot']]
            lines.extend([f'  RVT_CFGTR({r},0,TEEW_E{bits},0,HW_ALIGN_LAYOUT,{addr});',
                          f'  RVT_CFGTR_SHAPE({r},1,{h},1,{w});'])
        if kind in ('read', 'write'):
            a = e['arg']
            ptr = ('x', 'b', 'y')[a]
            g = e['gr']
            count = spec['elements'][a]
            delta = count//spec['ranks']
            addr = f"{ptr}+2*({e['start']}+r*{delta})"
            lines.extend([f'  RVT_CFGGR({g},0,TEEW_E16,0,FREE_LAYOUT,{addr});',
                          f'  RVT_CFGGR_SHAPE({g},1,{h},1,{w});',
                          f'  RVT_GR_STRIDE({g},FREE_LAYOUT,{count},{w},{w},1);',
                          f'  rvt_dma_ld({r},{g});' if a < 2 else f'  rvt_dma_st({g},{r});'])
        elif kind == 'convert':
            src = spec['events'][e['deps'][0]]['tr']
            lines.extend(['  rvt_cfg_satu(0, true);', '  rvt_cfg_round_mode(0);',
                          f'  rvt_cvt_f2f({r},{src});'])
        else:
            x, b = [spec['events'][i]['tr'] for i in e['deps'][:2]]
            cmd = 'fmm2_nt' if kind == 'nt' else 'fmm2a_nt'
            lines.extend(['  rvt_cfg_quant(0);', '  rvt_cfg_satu(0, false);',
                          f'  rvt_{cmd}({r},{x},{b},0,0,0);'])
    return '\n'.join(lines + ['}'] + _wrapper(entry))+'\n'


def validate(spec):
    """Reconstruct all data versions. Treat serialized edges as claims."""
    p = Burst(spec['ranks'])
    require(0 < len(spec['events']) <= 1024 and len(spec['slots']) <= 24
            and all(re.fullmatch('[a-z][a-z0-9_]{0,23}', s) for s in spec['slots']),
            'probe extent')
    for e in spec['events']:
        k = e['op']
        if k == 'wait':
            p.wait()
            continue
        name = e['slot']
        if k == 'read':
            p.load(name, e['shape'], e['arg'], gr=e['gr'], tr=e['tr'], start=e['start'])
        elif k == 'write':
            p.store(name)
        else:
            src = [p.events[i]['slot'] for i in e['deps']]
            if k == 'convert':
                p.cast(name, src[0], tr=e['tr'])
            else:
                require(k in ('nt', 'acc'), 'unknown computation')
                p.nt(name, src[0], src[1], k == 'acc', tr=e['tr'])
    result = p.finish()
    if spec.get('stagger'):
        first, second = spec['events'][:2]
        require(spec['stagger'] is True and spec['ranks'] == 4 and
                first['op'] == second['op'] == 'read' and
                all(first[k] != second[k] for k in ('slot', 'arg', 'tr', 'gr')),
                'independent initial panel loads required')
        result['stagger'] = True
    require(digest(result) == digest(spec) and max(p.finish()['elements']) < 2**30,
            'version, witness or size drift')


def pair(left, right, mode):
    """Two independent operations with observable prefix and suffix work."""
    require(mode in ('H', 'A', 'B', 'serial', 'AB', 'BA')
            and {left, right} <= {'load', 'store', 'matrix', 'vector'}, 'pair mode')
    p = Burst(1)
    for i, op in enumerate((left, right)):
        p.load(f'x{i}', (128*(i+1), 2048), tr=8+i)
        p.load(f'w{i}', (256, 2048), 1, tr=10+i)
        if op == 'store':
            p.load(f'd{i}', (64, 2048), tr=12+i)
    p.wait()
    for i in range(2):
        p.nt(f'a{i}', f'x{i}', f'w{i}', tr=14+i)
    p.wait()
    extra = []
    for n, i in enumerate({'H': (), 'A': (0,), 'B': (1,), 'serial': (0, 1),
                           'AB': (0, 1), 'BA': (1, 0)}[mode]):
        if n and mode == 'serial':
            p.wait()
        op = (left, right)[i]
        if op == 'load':
            p.load(f'l{i}', (256, 2048), tr=16+i)
            extra.append(f'l{i}')
        elif op == 'store':
            p.store(f'd{i}')
        elif op == 'matrix':
            p.nt(f'a{i}', f'x{i}', f'w{i}', True)
        else:
            p.cast(f'v{i}', f'a{i}', tr=16+i)
            extra.append(f'v{i}')
    if mode != 'H':
        p.wait()
    for i, op in enumerate((left, right)):
        p.cast(f'y{i}', f'a{i}', tr=18+i)
        p.store(f'y{i}')
        if op == 'store':
            p.store(f'd{i}')
    for s in sorted(extra):
        p.store(s)
    p.wait()
    return p.finish()


def reuse(period, rotate_tr, rotate_gr):
    """Independent DMA copies. Rebind only at an explicit reader fence."""
    require(type(period) is int and period in (1, 2, 4, 8)
            and type(rotate_tr) is type(rotate_gr) is bool, 'rotation')
    p = Burst(1)
    for i in range(16):
        key = f'd{i%period}'
        p.load(key, (64, 2048), i//8, tr=8+(i%2)*rotate_tr, gr=32+(i%2)*rotate_gr)
        p.store(key)
        p.wait()
    return p.finish()


def directions(reverse):
    """Move a ready store across an unrelated load."""
    p = Burst(1)
    p.load('src', (64, 1024), 1)
    p.wait()
    if reverse:
        p.store('src')
    p.load('dst', (64, 1024))
    if not reverse:
        p.store('src')
    p.wait()
    p.store('dst')
    p.wait()
    return p.finish()


def partition(kind, tasks, ranks, *, stagger=False):
    """Contiguous rank ownership. All per-task offsets advance together."""
    p = Burst(ranks)
    require(kind in ('dma', 'matrix', 'both') and type(tasks) is int
            and tasks in (4, 8, 16) and tasks % ranks == 0, 'partition')
    for _ in range(tasks//ranks):
        p.load('x', (128, 2048))
        p.load('w', (256, 2048), 1)
        if kind == 'dma':
            p.store('x')
            p.store('w')
        else:
            p.wait()
            for i in range(8):
                if i == 2 and kind == 'both':
                    p.load('d', (256, 2048))
                p.nt('a', 'x', 'w', i > 0)
            p.cast('y', 'a')
            p.store('y')
            if kind == 'both':
                p.store('d')
        p.wait()
    spec = p.finish()
    require(type(stagger) is bool, 'stagger')
    if stagger:
        spec['stagger'] = True
        validate(spec)
    return spec
