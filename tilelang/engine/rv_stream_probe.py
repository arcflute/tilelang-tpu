# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Opt-in observability probes over a replayed, full-K native allocation."""
import re
from .rv_stream_plan import require
from .rv_stream_nt import _preamble, _wrapper


def probe(plan, kind, repeat, order="sequential"):
    """The matrix and transfer chains have disjoint output slices and local intervals."""
    require(plan['execution_allowed'] is False and plan['cores'] == 4 and
            plan['cluster'] == [4, 1] and plan['output_leases']['merge'] == 4 and
            plan['tile'] == [256, 256, 2048] and plan['shape'][2] == 2048, 'probe domain')
    require(kind in ('small', 'matrix', 'copy', 'joint') and type(repeat) is int
            and repeat in (1, 2, 4, 8), 'probe work')
    require(order in ('sequential', 'reverse', 'inside', 'split') if kind == 'joint'
            else order == 'sequential', 'probe order')
    require(kind != 'joint' or repeat == 1, 'one joint step')
    a = plan['addresses']
    tiles = sorted(v for k, v in a.items() if k.startswith('X'))
    acc = [a['acc%d_0' % i] for i in range(4)]
    first, second = sorted(v for k, v in a.items() if k.startswith('W'))
    slots = [(v, 16384) for v in tiles + [first, second]] + [(v, 4096) for v in acc] + [(a['out'], 8192)]
    require(len(tiles) == 4 and all(lo % 64 == 0 and 0 <= lo < lo + n <= plan['problem']['capacity']
            and all(lo + n <= p or p + b <= lo for p, b in slots[:i])
            for i, (lo, n) in enumerate(slots)), 'probe intervals')
    # Element offsets consist of the constant term and one rank multiplier.
    def dma(op, reg, addr, arg, start, delta, rows, cols, count):
        return dict(op=op, tr=reg, addr=addr, arg=arg, start=start, delta=delta,
                    rows=rows, cols=cols, count=count)
    sync = [dict(op='wait')]
    work = []
    if kind in ('small', 'copy'):
        require(kind != 'small' or repeat < 4, 'small span')
        h, k = (64 * repeat, 256) if kind == 'small' else (256, 2048)
        loops = 1 if kind == 'small' else repeat
        size = h * k
        both = 4 * 128 * k if kind == 'small' else 16 * size
        sizes = [both, both, 4 * loops * size]
        for i in range(loops):
            work += [dma('read', 8, tiles[0], i % 2, i // 2 * size, both // 4, h, k, both),
                     dma('write', 8, tiles[0], 2, i * size, loops * size, h, k, sizes[2])] + sync
    else:
        h, k = 256, 2048
        block = h * k
        joint = kind == 'joint'
        ystride = 4 * h * h + joint * block
        sizes = [4 * block, (8 if joint else 4) * block, 4 * ystride]
        work = [dma('read', 8+i, x, 0, i*block, 0, h, k, sizes[0]) for i, x in enumerate(tiles)]
        work.append(dma('read', 12, first, 1, 0, block, h, k, sizes[1]))
        operations = [dict(op='nt' if j == 0 else 'acc', tr=13+i, x=8+i, addr=acc[i])
                      for j in range(repeat) for i in range(4)]
        tail = [dict(op='convert', tr=17+i, x=13+i, addr=a['out']+2048*i) for i in range(4)]
        tail += [dma('write', 31, a['out'], 2, 0, ystride, 1024, h, sizes[2])] + sync
        if joint:
            load = [dma('read', 21, second, 1, 4*block, block, h, k, sizes[1])]
            store = [dma('write', 21, second, 2, 4*h*h, ystride, h, k, sizes[2])] + sync
            if order == 'reverse':
                work += operations + tail + load + store
            elif order == 'sequential':
                work += load + store + operations + tail
            else:
                cut = 2
                if order == 'inside':
                    work += operations[:cut] + load + store + operations[cut:] + tail
                else:
                    work += load + operations[:cut] + store + operations[cut:] + tail
        else:
            work += operations + tail
    return dict(kind=kind, repeat=repeat, order=order, events=work, elements=sizes,
                ranks=4, execution_allowed=False, version=1)


def source(plan, entry, domain, **options):
    require(re.fullmatch('[a-z][a-z0-9]{3,20}', entry), 'test entry')
    spec = probe(plan, **options)
    lines = _preamble(entry, domain, spec['ranks'])
    for event in spec['events']:
        op = event['op']
        if op == 'wait':
            lines.append('  rvt_sync_i(0xdeadbeef, 0);')
            continue
        r = event['tr']
        bits = 32 if op in ('nt', 'acc') else 16
        h, w = event.get('rows', 256), event.get('cols', 256)
        if op != 'acc' and (op != 'write' or r == 31):
            lines += [f"  RVT_CFGTR({r},0,TEEW_E{bits},0,HW_ALIGN_LAYOUT,{event['addr']});",
                      f"  RVT_CFGTR_SHAPE({r},1,{h},1,{w});"]
        if op in ('read', 'write'):
            idx = event['arg']
            ptr = ['x', 'b', 'y'][idx]
            g = 35 if r == 21 and idx == 1 else 32 + idx
            addr = f"{ptr}+2*({event['start']}+r*{event['delta']})"
            lines += [f'  RVT_CFGGR({g},0,TEEW_E16,0,FREE_LAYOUT,{addr});',
                      f'  RVT_CFGGR_SHAPE({g},1,{h},1,{w});',
                      f"  RVT_GR_STRIDE({g},FREE_LAYOUT,{event['count']},{w},{w},1);",
                      f'  rvt_dma_ld({r},{g});' if op == 'read' else f'  rvt_dma_st({g},{r});']
        elif op == 'convert':
            lines += ['  rvt_cfg_satu(0, true);', '  rvt_cfg_round_mode(0);',
                      f"  rvt_cvt_f2f({r},{event['x']});"]
        else:
            cmd = 'fmm2_nt' if op == 'nt' else 'fmm2a_nt'
            lines += ['  rvt_cfg_quant(0);', '  rvt_cfg_satu(0, false);',
                      f"  rvt_{cmd}({r},{event['x']},12,0,0,0);"]
    return '\n'.join(lines + ['}'] + _wrapper(entry))+'\n'
