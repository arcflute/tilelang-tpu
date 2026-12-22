# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Work-item domains and per-lane placements for the explicit stream experiment."""
from .rv_stream_plan import require, resources, schedule
from .rv_stream_fragments import graph
from .rv_stream_domain import tile_domain
from .rv_stream_layout import valid


def prepare(rows, cols, width, policy):
    require(policy['version'] in (2, 3) and type(policy['version']) is int and cols==width,
            'v2 contiguous study')
    cores = policy['cores']
    advanced = policy['version'] == 3
    group = policy.get('group', 2) if advanced else 2
    domain = tile_domain(rows, cols, width, cores, policy['distribution'], group, policy['rotate'])
    if advanced and policy.get('reverse_odd'):
        for rank in range(1, cores, 2):
            for key in ('tiles', 'bytes'):
                domain[key][rank].reverse()
    require(len(set(domain['work']))==1 and min(domain['work'])>0, 'uniform domain')
    count = len(domain['tiles'][0])
    v = min(count, 1 if policy['strict'] else 2)
    require(all(type(policy[k]) is bool for k in ['strict','separate','rotate','probe']) and
            policy['pattern'] in ('U0','U2A','U2B','U3','U4','stream') and
            (not policy['separate'] or policy['pattern'] in ('U2A','U2B','U4','stream')),
            'fragment materialization policy')
    versions = policy.get('buffers', [v]*3) if advanced else [v]*3
    distance = policy.get('prefetch', v) if advanced else v
    require(max(versions) <= count and (not policy['strict'] or versions == [1]*3)
            and 0 < distance <= count, 'buffer counts')
    plan = schedule(count,count,True,'WCAB',versions,distance)
    nodes, deps, edges = graph(plan,width,policy['pattern'],2)
    if policy['strict']:
        require(policy['pattern']=='U0' and policy['method']=='serial', 'serial order')
        order, info = list(range(len(nodes))), {}
    else:
        from .rv_stream_timeline import search
        order, info = search(plan, nodes, deps, width, policy)
    if advanced:
        # Delay producer i until consumption at i-distance. A tile split into
        # independent parts needs every part of that predecessor here.
        for j, (task, _, _) in enumerate(nodes):
            tile, role = divmod(task, 4)
            if role < 2 and tile >= distance:
                deps[j].update(k for k, (prev, _, _) in enumerate(nodes)
                               if prev == 4*(tile-distance)+2)
        if not policy['strict']:
            pending = list(order)
            order = []
            while pending:
                index = next(i for i in pending if deps[i] <= set(order))
                order.append(index)
                pending.remove(index)
            ordinal = policy.get('exchange', 0)
            moves = [j for j, (a,b) in enumerate(zip(order,order[1:])) if a not in deps[b]]
            require(type(ordinal) is int and 0 <= ordinal <= len(moves), 'ready pair index')
            if ordinal:
                j = moves[ordinal-1]
                order[j:j+2] = reversed(order[j:j+2])
            info = dict(info, legal_exchanges=len(moves), exchange=ordinal)
    require(sorted(order)==list(range(len(nodes))) and
            all(deps[node] <= set(order[:j]) for j,node in enumerate(order)), 'schedule')
    events = [nodes[i] for i in order]
    expanded = [[4*tiles[t//4]+t%4, col, n] for tiles in domain['tiles'] for t,col,n in events]
    return dict(version='rv-hierarchy-v2', policy=policy, local=plan, ownership=domain,
                edges=edges, events=events, waves=[expanded], search=info)


def views(h, task, column, width):
    p = h['local']
    split = h['policy']['separate']
    pattern = h['policy']['pattern']
    roles = dict(U2A='A',U2B='B',U4='ABC',stream='BC').get(pattern,'') if split else ''
    return [(key+('R' if column else 'L'),0,width//2) if key[0] in roles
            else (key,column,width) for key in resources(task,p['versions'],p['window'])]


def choices(problem, h, width):
    sizes = {x['name']:x['size'] for x in problem['buffers']}
    names = sorted(sizes)
    candidates = []
    for order in (names,sorted(names,key=lambda k:k[-1]),names[::2]+names[1::2],
                  sorted(names,key=lambda k:(k[1],k[0],k[-1])),names[::-1]):
        for gap in (0,problem['alignment'],problem['bank_size']//2):
            addr, end = {}, 0
            for key in order:
                addr[key] = end
                end += sizes[key]+gap
            if valid(problem,addr) and addr not in candidates:
                candidates.append(addr)
    if h['policy']['separate']:
        candidates = [a for a in candidates if any(
            a[k[:-1]+'R']!=v+width for k,v in a.items() if k.endswith('L'))]
    require(candidates, 'independent native placement')
    return candidates


def prefix_events(domain, count):
    """A calibration subdomain only. Keep the original strides and all producer edges."""
    ids = domain['ownership']['tiles']
    require(len(ids) == 1 and ids[0] == list(range(len(ids[0]))) and
            type(count) is int and 0 < count < len(ids[0]), 'calibration domain')
    selected = [e for e in domain['events'] if e[0] // 4 < count]
    require(set(range(count * 4)) == {e[0] for e in selected}, 'incomplete prefix')
    return selected


def emit_domain(record, put, *, calibration_tiles=None):
    """Configuration fields persist per (engine, allocation, range)."""
    h, w = record['regions'], record['width']
    policy = h['policy']
    require(h==prepare(record['rows'],record['cols'],w,policy), 'hierarchical replay')
    addr = record['addresses']
    require(valid(record['problem'],addr) and addr in choices(record['problem'],h,w), 'native placement')
    n = policy['cores']
    ids = h['ownership']['tiles']
    if n>1 or policy['probe']:
        put('  unsigned rank = tpu_workitem_index();')
        if policy['probe']:
            put(f'  if (rank >= {n} || tpu_workitem_num() != {n}) return;')
    fields, gens, waits = {}, {}, []
    events = h['events'] if calibration_tiles is None else prefix_events(h, calibration_tiles)
    for j,(task,col,length) in enumerate(events):
        k = task%4
        regs = []
        keys = views(h,task,col,w)
        for slot,off,size in keys:
            require(off+length<=size,'out of allocation')
            key = (k!=2,slot,off,length)
            if key not in fields:
                r = 8+len(fields)
                require(r<32,'TR capacity')
                fields[key] = r
                put(f'  RVT_CFGTR({r},0,TEEW_E16,0,HW_ALIGN_LAYOUT,{addr[slot]+2*off});')
                put(f'  RVT_CFGTR_SHAPE({r},1,64,1,{length});')
            regs.append(fields[key])
        if k==2:
            if 'math' not in gens:
                put('  rvt_cfg_satu(0, false);')
                put('  rvt_cfg_round_mode(0);')
            gens['math'] = True
            put(f"  rvt_f{record['op']}({regs[2]}, {regs[0]}, {regs[1]});")
        else:
            role = keys[0][0][0]
            g = 32+'ABC'.index(role)
            offsets = [tiles[task//4]*128*w+col*2 for tiles in ids]
            expr = str(offsets[0])
            if n>1:
                delta = offsets[1]-offsets[0]
                if delta>0 and all(x==offsets[0]+i*delta for i,x in enumerate(offsets)):
                    expr += f' + rank * {delta}u'
                else:
                    expr = '('+''.join(f'rank=={i}?{x}:' for i,x in enumerate(offsets[:-1]))+str(offsets[-1])+')'
            contiguous = policy.get('compact',False) and length==w
            layout = 'CONTINUOUS_LAYOUT' if contiguous else 'FREE_LAYOUT'
            put(f'  RVT_CFGGR({g},0,TEEW_E16,0,{layout},{role.lower()} + {expr});')
            if gens.get(g)!=length:
                put(f'  RVT_CFGGR_SHAPE({g},1,64,1,{length});')
                if not contiguous:
                    put(f'  RVT_GR_STRIDE({g},FREE_LAYOUT,{64*w},{w},{w},1);')
                gens[g] = length
            put(f'  rvt_dma_ld({regs[0]}, {g});' if k<2 else f'  rvt_dma_st({g}, {regs[0]});')
        if policy['strict']:
            waits.append(j)
            put('  rvt_sync_i(0xdeadbeef, 0);')
    return dict(tr={str(r):list(k) for k,r in fields.items()},gr=dict(A=32,B=33,C=34),
                counts=[len(events)]*n, fences=waits, loop=[0,1,1,0])
