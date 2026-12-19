# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Partition a validated binary TIR tile into complete producer regions."""
from .rv_stream_plan import require, resources, verify


def partition(plan, width, pattern, pieces=2):
    verify(plan)
    require(pattern in ('U0', 'U1', 'U2A', 'U2B', 'U3', 'U4', 'U5')
            and type(pieces) is int and pieces in (2, 4)
            and type(width) is int and width > 0 and width % (64*pieces) == 0, 'partition domain')
    split = {'U0': '', 'U1': 'ABC', 'U2A': 'AC', 'U2B': 'BC',
             'U3': 'CW', 'U4': 'ABCW', 'U5': 'ABCW'}[pattern]
    parts, live, last, events, edges = [], {}, {}, [], []
    step = width//pieces
    for group in plan['groups']:
        wave = []
        for task in group:
            tile, role = divmod(task, 4)
            slots = resources(task, plan['versions'], plan['window'])
            edge = tile in (0, plan['count']-1)
            cut = 'ABCW'[role] in split and (pattern != 'U5' or edge)
            length = step if cut else width
            for col in range(0, width, length):
                index = len(events)
                event = [task, col, length]
                wave.append(event)
                events.append(event)
                for slot in slots:
                    write = role == 'ABC'.index(slot[0])
                    for lane_col in range(col, col+length, step):
                        atom = (slot, lane_col)
                        if atom in last:
                            prior = last[atom]
                            edges.append([prior, index, 'WAR' if write else 'RAW', slot, lane_col])
                        last[atom] = index
                        if write:
                            require(atom not in live, 'overwriting live fragment')
                            live[atom] = tile
                        else:
                            require(live.pop(atom, None) == tile, 'missing producer')
        parts.append(wave)
    require(not live, 'region drain')
    return dict(pattern=pattern, pieces=pieces, events=events, waves=parts, edges=edges,
                equivalent_small_tile=pattern == 'U4')


def emit_regions(record, put, parallel, fence):
    """Use distinct descriptors for live subviews and the original global row pitch."""
    p, width, cols = record['plan'], record['width'], record['cols']
    parts = record['regions']
    if parts.get('version') == 'rv-fragments-v1':
        from .rv_stream_fragments import replay
        require(not parallel and not fence and parts['pieces']==2
                and parts['pattern'] not in ('U5','fringe'), 'fixed descriptor study')
        require(parts == replay(p,width,parts['pattern'],parts['pieces'],parts['events']),
                'fragment drift')
        require(record['source']==record['layout']['native_input']['source'],
                'fragment input identity')
    else:
        require(parts == partition(p, width, parts['pattern'], parts['pieces']), 'region drift')
    addr = record['addresses']
    registers, configs, gr, generations = {}, {}, {}, {}
    counts = []
    for j, wave in enumerate(parts['waves']):
        if parts['pieces'] == 4 or parts['pattern'] == 'U5':
            require(j == 0 or j-1 in fence, 'cross-wave descriptor reuse')
            registers.clear()
        if parallel:
            put('  rvt_parallel(1);')
        for task, col, length in wave:
            tile, kind = divmod(task, 4)
            slots = resources(task, p['versions'], p['window'])
            regs = []
            for slot in slots:
                # A descriptor is never changed inside another fragment's lifetime.
                key = (kind != 2, slot, col, length)
                if key not in registers:
                    r = 8+len(registers)
                    require(r < 32, 'fixed descriptor capacity')
                    registers[key] = r
                    configs[f'{j}.{r}'] = list(key)
                    put(f'  RVT_CFGTR({r},0,TEEW_E16,0,HW_ALIGN_LAYOUT,{addr[slot]+2*col});')
                    put(f'  RVT_CFGTR_SHAPE({r},1,64,1,{length});')
                regs.append(registers[key])
            if kind == 2:
                if not generations.get('math'):
                    put('  rvt_cfg_satu(0, false);')
                    put('  rvt_cfg_round_mode(0);')
                generations['math'] = generations.get('math', 0)+1
                put(f"  rvt_f{record['op']}({regs[2]}, {regs[0]}, {regs[1]});")
            else:
                role = slots[0][0]
                g = gr.setdefault(role, 32+'ABC'.index(role))
                pointer = record['starts'][tile]+2*col
                put(f'  RVT_CFGGR({g},0,TEEW_E16,0,FREE_LAYOUT,{role.lower()} + {pointer});')
                if generations.get(role) != length:
                    put(f'  RVT_CFGGR_SHAPE({g},1,64,1,{length});')
                    put(f'  RVT_GR_STRIDE({g},FREE_LAYOUT,{64*cols},{cols},{cols},1);')
                    generations[role] = length
                put(f'  rvt_dma_ld({regs[0]}, {g});' if kind < 2 else
                    f'  rvt_dma_st({g}, {regs[0]});')
        if parallel:
            put('  rvt_parallel(0);')
        if j in fence:
            put('  rvt_sync_i(0xdeadbeef, 0);')
        counts.append(len(wave))
    return dict(tr=configs, gr=gr, counts=counts, loop=[0, 1, 1, 0])
