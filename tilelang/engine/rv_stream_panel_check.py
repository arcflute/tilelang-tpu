# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Read-only interval and value consumer for dense, no-alias panel graphs.

The input may be a deserialized graph. All provenance is recomputed from
the operand rectangles. Command-level completion remains a separate check.
"""
from collections import Counter

from .rv_stream_plan import require


def verify_panels(graph):
    """Validate epoch, last use and output ownership without invoking the producer."""
    m, n, depth = graph['shape']
    h, w, bk = graph['tile']
    a, b = graph['cluster']
    r, c = graph['rank_grid']
    op = graph['op']
    bf = op == 'w8a16'
    if 'granularity' in graph:
        require(type(graph['granularity']) is int and graph['granularity'] == 1
                and h in (64, 128, 256, 512) and w in (128, 256, 512)
                and bk in (1024, 2048), 'unverified tile contract')
    base = 'bf16' if bf else 'fp16'
    multi = graph['version'] == 'rv-group-panel-v2'
    mode = graph.get('assembly')
    if multi:
        require(bf and mode in ('vector', 'strips') and bk in (128, 256, 512, 1024, 2048)
                and (w in (128, 256) or (w == 512 and graph.get('granularity') == 1
                                         and mode == 'vector' and bk in (1024, 2048)))
                and graph['quantum'] == [128, 128]
                and graph['load_k'] == graph['cast_k'] == (128 if mode == 'strips' else bk)
                and (graph['cache'] == 'dequant' or (mode == 'vector' and
                     graph['cache'] == 'reload' and graph['keep'] != 'W')), 'group layout')
        if mode == 'vector':
            for t in ('weight', 'scale', 'convert', 'dequant'):
                values = [e for e in graph['nodes'] if e['kind'] == t]
                unique = len({tuple(e['rect']) for e in values})
                expect = a if graph['cache'] == 'reload' else 1
                require(len(values) == unique * expect and all(
                    len(e['users']) == (a if t == 'dequant' and expect == 1 else 1)
                    for e in values), 'quantized consumer scope')
    else:
        require(mode is None and graph['version'] == 'rv-output-panel-v1', 'version')
    require(graph['noalias'] is True
            and graph['execution_allowed'] is False, 'domain')
    require(op in ('bias', 'bias_silu', 'w8a16', 'gemm') and
            all(type(v) is int and v > 0 for v in (r, c, h, w, bk, a, b, m, n, depth))
            and m % (r*h*a) == n % (c*w*b) == depth % bk == 0, 'shape')
    require(multi or not bf or (bk in (64, 128) and w == 128 and depth % 128 == 0), 'group')
    require(graph['strides'] == dict(X=depth, W=depth, Y=n, scale=depth//128, bias=1),
            'address pitch')
    require(graph['cores'] == len(graph['owners']) == len(graph['clusters']) == r*c
            and r*c in (1, 2, 4) and graph['groups'] == r, 'rank count')
    rows, cols = m//(r*h*a), n//(c*w*b)
    require(graph['loops'] == [rows, cols] and graph['walk'] in ('row', 'column', 'snake'),
            'loop extent')
    step = graph['panel']
    along = graph['walk'] == 'column'
    require(step is None or type(step) is int and 1 <= step <= (rows if along else cols),
            'prefix bound')
    nodes = graph['nodes']
    order = graph['order']
    require(sorted(order) == list(range(len(nodes))), 'sequence')
    pos = {i: j for j, i in enumerate(order)}
    readers = [[] for _ in nodes]
    for i, e in enumerate(nodes):
        require(e['id'] == i and type(e['outer']) is bool, 'version')
        role = e['role']
        unit = {'X': 'load', 'W': 'load', 'bias': 'load', 'scale': 'load',
                'acc': 'matrix', 'scale_view': 'view', 'Y': 'store'}
        if multi and mode == 'strips':
            unit['scaled'] = 'view'
        require(e['engine'] == unit.get(role, 'vector') and
                e['space'] == ('global' if role == 'Y' else 'local'), 'operation type')
        for p in e['args']:
            require(type(p) is int and 0 <= p < i and pos[p] < pos[i]
                    and (not e['outer'] or nodes[p]['outer']), 'dependency')
            readers[p].append(i)
    for e, uses in zip(nodes, readers):
        require(e['users'] == uses and bool(uses) == (e['role'] != 'Y'), 'last reader')
    coverage, loads, counts = set(), Counter(), Counter()
    for rank, grid in enumerate(graph['clusters']):
        x0 = rank//c * (m//r)
        y0 = rank % c * (n//c)
        expected = [(x0+i*h*a, y0+j*w*b) for i in range(rows) for j in range(cols)]
        if along:
            expected.sort(key=lambda ij: ij[::-1])
        elif graph['walk'] == 'snake':
            for i in range(1, rows, 2):
                expected[i*cols:(i+1)*cols] = reversed(expected[i*cols:(i+1)*cols])
        require(grid == [[i, i+h*a, j, j+w*b] for i, j in expected[:step]], 'ownership')
        require(graph['owners'][rank] == [[i+u*h, i+(u+1)*h, j+v*w, j+(v+1)*w]
                for i, j in expected[:step] for u in range(a) for v in range(b)], 'tile list')
        values = {}
        epoch = None
        for i, j in expected[:step]:
            local = set()
            outer = j if along else i
            for idx in order:
                e = nodes[idx]
                if e['outer'] and outer == epoch:
                    continue
                role, kind = e['role'], e['kind']
                counts[kind] += 1
                args = [values[t] for t in e['args']]
                rect = tuple(e['rect'])
                require(all(type(z) is int for z in rect), 'rectangle')
                if role in ('X', 'W', 'bias', 'scale'):
                    require(not args and e['engine'] == 'load', 'load')
                    if role in ('X', 'W'):
                        u, v, k, end = rect
                        q, length, size = (i, h, a) if role == 'X' else (j, w, b)
                        narrow = mode == 'strips' and role == 'W'
                        gran, span = (128, 128) if narrow else (length, bk)
                        require(u in range(0, length*size, gran) and v == u+gran
                                and k in range(0, depth, span) and end == k+span, 'operand')
                        value = (role, q+u, k)
                        typ = 'e4m3fn' if bf and role == 'W' else base
                        require(kind == ('activation' if role == 'X' else 'weight'), 'operand role')
                    elif role == 'scale':
                        u, v, k, end = rect
                        gn, gk = (w//128, bk//128) if mode == 'vector' else (1, 1)
                        require(bf and kind == 'scale' and u in range(0, b*w//128, gn)
                                and v == u+gn and k in range(0, depth//128, gk)
                                and end == k+gk, 'group index')
                        value, typ = ('scale', j//128+u, k), 'bf16'
                    else:
                        u, v = rect
                        require(kind == 'bias' and u in range(0, b*w, w) and v == u+w, 'bias axis')
                        value, typ = ('bias', j+u), 'fp16'
                    loads[role] += 1
                elif role in ('converted', 'scale_view', 'scaled', 'piece'):
                    u, v, k, end = rect
                    narrow = mode == 'strips' and role != 'scaled'
                    gn, gk = (128, 128) if narrow else (w, bk)
                    require(bf and v == u+gn and end == k+gk and
                            (role != 'piece' or narrow), 'dequant shape')
                    if multi and role == 'scaled':
                        require(e['groups'] == [[y, t, y//128, t//128]
                                for y in range(u, v, 128) for t in range(k, end, 128)],
                                'assembly mapping')
                    item = (j+u, k)
                    if mode == 'strips' and role == 'scaled':
                        need = [('piece', j+y, t) for y in range(u, v, 128)
                                for t in range(k, end, 128)]
                        require(kind == 'assemble' and args == need, 'incomplete K or N')
                    elif role == 'converted':
                        require(kind == 'convert' and args == [('W', *item)], 'weight cast')
                    elif role == 'scale_view':
                        require(kind == 'broadcast' and args == [('scale', (j+u)//128, k//128)],
                                'scale group')
                    else:
                        require(kind == 'dequant' and args == [('converted', *item),
                                ('scale_view', *item)], 'dequant inputs')
                    value, typ = (role, *item), 'bf16'
                elif role == 'bias32':
                    u, v = rect
                    require(v == u+w and kind == 'broadcast_bias' and args == [('bias', j+u)],
                            'bias conversion')
                    value, typ = ('bias32', j+u), 'fp32'
                else:
                    u, v, y, z = rect[:4]
                    require(u in range(0, a*h, h) and v == u+h and y in range(0, b*w, w)
                            and z == y+w, 'output shape')
                    t = (i+u, j+y)
                    value, typ = (role, *t), 'fp32'
                    if role == 'acc':
                        k, end = rect[4:]
                        require(k in range(0, depth, bk) and end == k+bk and
                                kind == ('accumulate_nt' if k else 'overwrite_nt'), 'K mode')
                        tail = [('acc', *t, k)] if k else []
                        require(args == [('X', t[0], k), ('scaled' if bf else 'W', t[1], k)]
                                + tail, 'accumulator epoch')
                        value = ('acc', *t, end)
                    else:
                        require(len(rect) == 4, 'tail rank')
                        if role == 'post':
                            require(kind == 'add' and op in ('bias_silu', 'bias') and
                                    args == [('acc', *t, depth), ('bias32', t[1])], 'tail bias')
                        elif role == 'activation32':
                            require(op == 'bias_silu' and kind == 'silu' and args == [('post', *t)],
                                    'tail activation')
                        elif role == 'output':
                            before = {'bias': ('post', *t), 'bias_silu': ('activation32', *t)}
                            require(kind == 'round' and args == [before.get(op, ('acc', *t, depth))],
                                    'single final rounding')
                            typ = base
                        else:
                            require(role == 'Y' and kind == 'write' and args == [('output', *t)]
                                    and t not in coverage and not e['outer'], 'output coverage')
                            coverage.add(t)
                            local.add(t)
                            typ = base
                require(e['dtype'] == typ, 'value precision')
                values[idx] = value
            require(len(local) == a*b, 'cluster coverage')
            epoch = outer
    require(len(coverage) == (r*c*step*a*b if step else m*n//(h*w)), 'output domain')
    return dict(tiles=len(coverage), loads=dict(loads), operations=dict(counts))


def verify_output_lease(graph):
    """Check drain epochs and store unions without invoking the scheduler."""
    verify_panels(graph)
    info = graph['output_leases']
    depth, step = info['slots'], info['merge']
    h, w, _ = graph['tile']
    typed = graph['op'] in ('bias', 'bias_silu', 'w8a16') and graph.get('join_source') == 'typed-subview'
    require((graph['op'] == 'gemm' or (typed and step == depth))
            and type(depth) is int and type(step) is int
            and (depth in (2, 4) or (depth == 1 and graph.get('granularity') == 1))
            and (graph.get('granularity') is None or h * step <= 1024)
            and step in (1, depth) and graph['cluster'][1] == 1
            and h % 64 == w % 64 == 0, 'output layout')
    live, done, origins = {}, set(), set()
    nodes, pitch = graph['nodes'], graph['shape'][1]
    logical = {i for i, item in enumerate(nodes) if item['kind'] == 'write'}
    groups = {x['logical'][0]: x for x in info['bundles']}
    require(len(groups) == len(info['bundles']) and len(groups)*step == len(logical)
            and len(info['rotation']) == len(nodes), 'bundle count')
    for i in info['issues']:
        item = nodes[i]
        require(i not in done and set(item['args']) <= done, 'ordering')
        if i in logical:
            packet = groups[i]
            first, col = packet['origin']
            require(len(packet['logical']) == len(packet['sources']) == step
                    and packet['height'] == h*step and packet['pitch'] == pitch
                    and packet['drain'] is True, 'drain')
            for off, (ld, st) in enumerate(zip(packet['sources'], packet['logical'])):
                lane = info['rotation'][st]
                row = first + off*h
                require(st in logical and st not in done and live.pop(lane, None) == ld
                        and (step == 1 or lane == off) and nodes[st]['args'] == [ld]
                        and nodes[st]['rect'] == [row, row+h, col, col+w], 'DMA region')
                done.add(st)
                origins.add((row, col))
        else:
            if item['kind'] == 'round':
                slot = info['rotation'][i]
                require(type(slot) is int and 0 <= slot < depth and slot not in live,
                        'source overwritten')
                live[slot] = i
            done.add(i)
    require(len(origins) == len(logical) and len(done) == len(nodes) and not live,
            'missing write or drain')
    return len(groups)


def verify_wave(graph):
    """Validate final reductions, vector work, and the boundary between waves."""
    verify_panels(graph)
    nodes = graph['nodes']
    order = graph['order']
    policy = graph['waves']
    size, ahead, outer = (policy[k] for k in ('size', 'ahead', 'invariants'))
    writes = [i for i in order if nodes[i]['role'] == 'Y']
    require(all(type(x) is int for x in (size, ahead, outer))
            and 1 <= size <= len(writes) and 0 <= ahead <= len(writes)
            and outer == sum(n['outer'] for n in nodes), 'wave bound')
    require(all(nodes[i]['outer'] == (pos < outer) for pos, i in enumerate(order)),
            'outer definition scope')
    end = graph['shape'][2]
    ends = [i for i in order if nodes[i]['role'] == 'acc' and nodes[i]['rect'][-1] == end]
    require([nodes[i]['rect'][:4] for i in ends] == [nodes[i]['rect'] for i in writes],
            'final accumulator ownership')
    position = {i: pos for pos, i in enumerate(order)}
    # Compute the prerequisite set of each output using a single forward
    # pass. At each boundary check sets, independent of traversal ties.
    closure = {}
    dependent = set()
    prefix = set(order[:outer])
    for idx in order:
        n = nodes[idx]
        closure[idx] = {idx}.union(*(closure[key] for key in n['args']))
        if n['engine'] == 'matrix' or dependent.intersection(n['args']):
            dependent.add(idx)
        if n['role'] == 'acc' and n['rect'][-1] < end:
            prefix.update(closure[idx])
    previous = -1
    for start in range(0, len(writes), size):
        stop = start + size
        group = ends[start:stop]
        inputs = set().union(*(closure[i] for i in writes[start:stop+ahead]))
        prefix.update(inputs.difference(dependent))
        require(set(order[:position[group[0]]]) == prefix, 'lookahead frontier')
        prefix.update(*(closure[i] for i in writes[start:stop]))
        require(set(order[:position[writes[min(stop, len(writes))-1]]+1]) ==
                prefix, 'trailing work outside wave')
        require(previous < position[group[0]], 'too many live final accumulators')
        stagger = policy.get('stagger', False)
        require(type(stagger) is bool and (not stagger or size > 1), 'epilogue distance')
        lag = policy.get('tail_distance', 1 if stagger else size-1)
        require(type(lag) is int and 0 <= lag < size and
                (not stagger or 'tail_distance' not in policy), 'invalid tail placement')
        for j, i in enumerate(group):
            first = min(position[x] for x in nodes[i]['users'])
            barrier = group[min(j+lag, len(group)-1)]
            require(first > position[barrier], 'premature epilogue')
            if j+lag+1 < len(group):
                require(position[writes[start+j]] < position[group[j+lag+1]], 'late epilogue')
        previous = position[writes[min(stop, len(writes))-1]]
    if 'output_leases' in graph:
        info = graph['output_leases']
        aliases = {st: b['logical'][0] for b in info['bundles'] for st in b['logical']}
        expected = [aliases.get(i, i) for i in order
                    if i not in aliases or any(b['logical'][-1] == i for b in info['bundles'])]
        require(expected == info['issues'], 'reordered physical issues')
        verify_output_lease(graph)
    return len(writes)
