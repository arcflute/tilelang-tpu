# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Bounded panel design space shared by opt-in experimental emitters.

All sizes describe actual matrix operations. Consecutive output tiles can
share a resident panel without sharing an accumulator. Joined stores have
their own lease depth. No proposal authorizes an allocation or execution.
"""
from collections import Counter, defaultdict
from itertools import product

from .rv_contracts import digest
from .rv_stream_panels import panel_graph, output_leases
from .rv_stream_plan import require
from .rv_stream_waves import arrange


def geometries(shape, ranks, *, heights=(64, 128, 256, 512),
               widths=(128, 256, 512), depths=(1024, 2048)):
    """Yield the same set for any permutation of the target's tile domain."""
    require(type(ranks) is int and ranks in (1, 2, 4) and len(shape) == 3
            and all(type(x) is int and x > 0 for x in shape), 'extent')
    for g, h, w, k in product((1, 2, 4), sorted(set(heights)),
                              sorted(set(widths)), sorted(set(depths))):
        if g <= ranks:
            yield g, h, w, k


def structures(op, shape, ranks=4, **domain):
    """Factor the space by grid, resident axis, wave, leases, and layout.

    Use complete divisors within each geometry and diagonal combinations of
    layout/timing, rather than a prefix of the full Cartesian product.
    """
    m, n, k = shape
    native = op == 'gemm'
    quant = op == 'w8a16'
    for g, h, w, depth in geometries(shape, ranks, **domain):
        for a in (1, 2, 4, 8):
            def proposal(**extra):
                options = dict(groups=g, cluster=[a, 1], keep='X', order='row',
                               wave=a, ahead=1, defer=True, merge=min(a, 4))
                if native:
                    options.update(layout=2, slots_out=min(a, 4))
                    if depth == k:
                        options.update(granularity=1, direct=True, weight_layout='compact',
                                       binding=dict(local=1, tr=1, gr=1),
                                       n_pipeline=dict(versions=2, after_nt=None))
                else:
                    options.update(granularity=1, pipeline=False)
                    if quant:
                        options.update(assembly='vector')
                options.update(extra)
                return dict(shape=list(shape), tile=[h, w, depth], options=options)
            yield proposal()
            if m % (a*g*h) or n % (w*(ranks//g)) or k % depth:
                continue
            r = min(a, 4)
            if native and depth == k:
                yield proposal(weight_layout='separate_bank')
                for cut in sorted({1, max(1, a//2), a}):
                    yield proposal(n_pipeline=dict(versions=2, after_nt=cut),
                                   weight_layout='separate_bank')
                yield proposal(binding=dict(local=0, tr=0, gr=0),
                               n_pipeline=dict(versions=1, after_nt=None))
                if 1 < a <= 4:
                    yield proposal(cache='reload', binding=dict(local=0, tr=0, gr=0),
                                   n_pipeline=dict(versions=1, after_nt=None))
            if a > 1:
                for count in (1, 2):
                    if count < r:
                        yield proposal(merge=count, **(dict(slots_out=count) if native else {}))
                        yield proposal(merge=count, wave=count,
                                       **(dict(slots_out=count) if native else {}))
            if not native:
                yield proposal(pipeline=True)
                if quant and a > 1:
                    yield proposal(cache='reload')
                if depth == k and a <= 4:
                    early = dict(fetch_after=max(1, a//2), prepare_before_store=False)
                    if quant:
                        early.update(scale_after=max(1, a//2))
                    yield proposal(window=early)
                    if op == 'bias_silu' and h > 64:
                        yield proposal(window=early, epilogue_rows=64)
            if a in (1, 2, 4):
                for keep, order in [('W', 'column'), ('none', 'snake')]:
                    alt = proposal(keep=keep, order=order, merge=1)
                    if native:
                        opts = alt['options']
                        for key in ('granularity', 'direct', 'n_pipeline', 'binding', 'weight_layout'):
                            opts.pop(key, None)
                        opts.update(slots_out=1)
                    yield alt


def graph(op, spec, ranks=4):
    """Make SSA and the physical lease map before trying target allocation."""
    o = spec['options']
    keys = ('groups', 'cluster', 'keep', 'order', 'defer', 'granularity',
            'assembly', 'cache', 'direct')
    g = panel_graph(op, spec['shape'], spec['tile'], ranks, **{k: o[k] for k in keys if k in o})
    arrange(g, o['wave'], o['ahead'])
    lease = output_leases(g, o.get('slots_out', o['merge']), o['merge'])
    if o['merge'] > 1 or op == 'gemm' and 'granularity' in o:
        g['output_leases'] = lease
    if 'n_pipeline' in o:
        from .rv_stream_iterations import schedule_iterations
        from .rv_stream_binding import validate
        rule = schedule_iterations(g, **o['n_pipeline'])
        validate(o['binding'], rule)
        require(o['weight_layout'] == 'compact' or g['loops'][1] > 1, 'no second weight')
        g.update(n_pipeline=rule, binding=o['binding'])
    if 'window' in o:
        from .rv_stream_engine import prepare
        g['engine_window'] = prepare(g, **o['window'])
    return g


def geometry_features(g):
    """Account for the first copy and each subsequent inner/outer iteration."""
    m, n, k = g['shape']
    h, w, bk = g['tile']
    a, b = g['cluster']
    gm, gn = g['rank_grid']
    ni, nj = g['loops']
    epochs = nj if g['walk'] == 'column' else ni
    graph, copies = g['nodes'], ni * nj
    ops, traffic = Counter(), Counter()
    readers = defaultdict(list)
    for node in graph:
        count = epochs if node['outer'] else copies
        ops[node['kind']] += count
        if node['engine'] in ('load', 'store'):
            i, j, l, u = node['rect'] if len(node['rect']) == 4 else [*node['rect'], 0, 1]
            size = 1 if node['role'] == 'W' and g['op'] == 'w8a16' else 2
            traffic[node['role']] += count*(j-i)*(u-l)*size
        readers[node['role']].append(len(node['users']) * (copies//count))
    lease = g.get('output_leases', {})
    merge = lease.get('merge', 1)
    nt = ops['overwrite_nt']+ops['accumulate_nt']
    require(nt*h*w*bk*gm*gn == m*n*k and traffic['Y']*gm*gn == m*n*2,
            'arithmetic or output coverage')
    return dict(ops=dict(ops), per_rank=dict(traffic), traffic={x:y*gm*gn for x,y in traffic.items()},
                matrix=nt, stores=copies*a*b//merge, readers=dict(readers),
                accumulator_bytes=h*w*4*a*b, resident_rows=a*h, store_rows=merge*h,
                rank_shape=[m//gm, n//gn], reduction=k//bk, assigned_bytes=None)


def signature(s):
    o = s['options']
    return (tuple(s['tile']), o['groups'], o['keep'], tuple(o['cluster']),
            o['wave'], o['merge'], o.get('weight_layout'), o.get('cache', 'dequant'))


def shortlist(pool, limit):
    """Reserve distinct projections before filling remaining seats by cost.

    Every row contains spec and a scalar cost. Coverage is computed on
    already accepted legal rows. Only the canonical structure breaks ties.
    """
    require(type(limit) is int and limit >= 0, 'capacity')
    pending = {}
    for row in pool:
        key = digest(row['spec'])
        require(key not in pending or pending[key]['cost'] == row['cost'], 'unstable score')
        pending[key] = row
    chosen, seen = [], set()
    def axes(r):
        tile, grid, keep, cluster, wave, merge, layout, cache = signature(r['spec'])
        return {('height', tile[0]), ('width', tile[1]), ('depth', tile[2]),
                ('grid', grid), ('axis', keep), ('cluster', cluster), ('lease', merge),
                ('wave', wave), ('layout', layout), ('sharing', cache)}
    dimension = {i: axes(r) for i, r in pending.items()}
    while pending and len(chosen) < limit:
        i = min(pending, key=lambda k: (-len(dimension[k]-seen), pending[k]['cost'], k))
        chosen.append(dict(pending.pop(i), coverage_gain=len(dimension[i]-seen)))
        seen.update(dimension[i])
    return chosen
