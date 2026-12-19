# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Explicit single-call traffic controls. No counters or clock reads."""
from .rv_stream_plan import require
from .rv_stream_layout import valid


def traffic(record, kind, put):
    addr = record['addresses']
    w = record['width']
    require(record['op'] == 'add' and record['cols'] == w and w in (8192, 16384)
            and valid(record['problem'], addr) and record['plan']['versions'] == [2]*3
            and kind in ('empty','copy','alternate','batched','reverse',
                         'chain1','chain4','chain16'), 'traffic scope')
    if kind == 'empty':
        return
    pairs = kind in ('alternate','batched','reverse')
    count = 65536//w
    tr = {}
    def local(k):
        i = 8+len(tr)
        tr[k] = i
        put(f'  RVT_CFGTR({i},0,TEEW_E16,0,HW_ALIGN_LAYOUT,{addr[k]});')
        put(f'  RVT_CFGTR_SHAPE({i},1,64,1,{w});')
    local('A0')
    if kind != 'copy':
        local('B0')
    if pairs:
        local('A1')
        local('B1')
    if kind.startswith('chain'):
        local('C0')
        put('  rvt_cfg_satu(0, false);\n  rvt_cfg_round_mode(0);')

    def dma(port, slot, index):
        g, t = 32+'abc'.index(port), tr[slot]
        put(f'  RVT_CFGGR({g},0,TEEW_E16,0,FREE_LAYOUT,{port} + {128*w*index});')
        put(f'  RVT_CFGGR_SHAPE({g},1,64,1,{w});')
        put(f'  RVT_GR_STRIDE({g},FREE_LAYOUT,{64*w},{w},{w},1);')
        put(f'  rvt_dma_st({g}, {t});' if port == 'c' else f'  rvt_dma_ld({t}, {g});')

    for i in range(count):
        slot = str(i%2 if pairs else 0)
        for role in ('a' if kind == 'copy' else 'ba' if kind == 'reverse' else 'ab'):
            dma(role, role.upper()+slot, i)
        if pairs:
            # Both streams must be fetched, but only alternating full tiles are observed.
            if kind == 'batched' and i%2 == 0:
                continue
            if kind == 'batched':
                dma('c','A0',i-1)
            dma('c', 'B1' if i%2 else 'A0', i)
        else:
            src, dst = 'A0','C0'
            for _ in range(int(kind[5:]) if kind.startswith('chain') else 0):
                put(f"  rvt_fadd({tr[dst]}, {tr[src]}, {tr['B0']});")
                src, dst = dst, src
            dma('c', src, i)
