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
    base = 'bf16' if bf else 'fp16'
    require(graph['version'] == 'rv-output-panel-v1' and graph['noalias'] is True
            and graph['execution_allowed'] is False, 'domain')
    require(op in ('bias', 'bias_silu', 'w8a16', 'gemm') and
            all(type(v) is int and v > 0 for v in (r, c, h, w, bk, a, b, m, n, depth))
            and m % (r*h*a) == n % (c*w*b) == depth % bk == 0, 'shape')
    require(not bf or (bk in (64, 128) and w == 128 and depth % 128 == 0), 'group')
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
                        require(u in range(0, length*size, length) and v == u+length
                                and k in range(0, depth, bk) and end == k+bk, 'operand')
                        value = (role, q+u, k)
                        typ = 'e4m3fn' if bf and role == 'W' else base
                        require(kind == ('activation' if role == 'X' else 'weight'), 'operand role')
                    elif role == 'scale':
                        u, v, k, end = rect
                        require(bf and kind == 'scale' and 0 <= u < b and v == u+1
                                and 0 <= k < depth//128 and end == k+1, 'group index')
                        value, typ = ('scale', j//128+u, k), 'bf16'
                    else:
                        u, v = rect
                        require(kind == 'bias' and u in range(0, b*w, w) and v == u+w, 'bias axis')
                        value, typ = ('bias', j+u), 'fp16'
                    loads[role] += 1
                elif role in ('converted', 'scale_view', 'scaled'):
                    u, v, k, end = rect
                    require(bf and v == u+w and end == k+bk, 'dequant shape')
                    item = (j+u, k)
                    if role == 'converted':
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
