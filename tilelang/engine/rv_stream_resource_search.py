# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Resource-sensitive beam for dense no-alias panel experiments.

Each pass yields emitter arguments, never a replacement schedule. Physical
features are absent until measured by a lowering or decoding callback.
"""
import json
from hashlib import sha256
from collections import Counter, defaultdict
from itertools import product
from .rv_stream_binding import candidates, choice, colorable, interference, trace
from .rv_stream_panel_cost import accesses
from .rv_stream_panels import panel_graph, expand, output_leases
from .rv_stream_panel_check import verify_panels, verify_wave
from .rv_stream_plan import require
from .rv_stream_iterations import schedule_iterations, bind_descriptors
from .rv_stream_waves import arrange


def reuse_regions(plan, rank):
    """Value keys incorporate the entire input DAG, including each conversion."""
    require(plan['noalias'] is True, 'unknown aliases')
    keys, regions = {}, defaultdict(list)
    for e in expand(plan, rank):
        i = e['issue']
        if e['engine'] in ('matrix', 'store') or any(v not in keys for v in e['deps']):
            continue
        key = (rank, e['role'], tuple(e['rect']), plan['strides'].get(e['role']),
               e['dtype'], e['kind'], tuple(map(tuple, e.get('groups', []))),
               tuple(keys[v] for v in e['deps']))
        keys[i] = key
        regions[key].append(i)
    return regions


def features(plan, *, instructions=None):
    """Aggregate the slowest logical path without imputing missing timing."""
    verify_panels(plan)
    ranks, details = [], []
    for rank in range(plan['cores']):
        seq = list(accesses(plan, rank))
        dma = [e for e in seq if e['engine'] in ('load', 'store')]
        nt = [e for e in seq if e['engine'] == 'matrix']
        mac = sum(e['work'] for e in nt)
        regions = reuse_regions(plan, rank)
        require(mac > 0 and seq[-1]['drain'], 'empty or undrained path')
        counts = Counter()
        segments = []
        for node in seq:
            counts[node['engine']] += 1
            if node['drain']:
                segments.append(dict(counts))
                counts.clear()
        raw = dict(bytes=sum(e['work'] for e in dma), dma=len(dma),
                   reloads=sum(len(v)-1 for v in regions.values()),
                   operations=len(seq), mac=mac, matrices=len(nt), drains=len(segments),
                   vectors=sum(e['engine'] == 'vector' for e in seq),
                   bytes_per_mac=sum(e['work'] for e in dma)/mac)
        raw.update(weight_loads=sum(e['role'] == 'W' for e in dma),
                   activation_loads=sum(e['role'] == 'X' for e in dma),
                   aux_bytes=sum(e['work'] for e in dma if e['role'] in ('bias', 'scale')),
                   dequant=sum(e['kind'] == 'dequant' for e in seq))
        record = dict(rank=rank, segments=segments, source_count=len(regions))
        if 'binding' in plan:
            spec = plan['binding']
            if plan['cache'] == 'reload':
                require('descriptor_epoch' in plan, 'replica placement required')
                record['conflicts'] = interference(seq)
                rows = trace(plan, bind_descriptors(seq, plan['descriptor_epoch']))
                record['replicas'] = rows
                for name in spec:
                    raw[name+'_recurrences'] = len({e['resources'][name]['definition']
                                                   for e in rows
                                                   if e['resources'][name]['previous'] is not None})
                raw['lead'] = sum(e['first_read']-e['producer']-1 for e in rows)
                raw['crosses'] = sum(sum(n['drain'] for n in seq[e['producer']:e['first_read']])
                                     for e in rows)
                ranks.append(raw)
                details.append(record)
                continue
            require(colorable(seq, spec), 'resource overlap')
            record['conflicts'] = interference(seq)
            record['intervals'] = intervals(seq, spec)
            # Count prior definitions in each class before concrete placement.
            weight_events = [e for e in seq if e['kind'] == 'weight']
            for resource, mode in spec.items():
                raw[resource+'_recurrences'] = len(weight_events) - len({
                    choice(mode, e['iteration']) for e in weight_events})
        if 'binding' in plan and 'descriptor_epoch' in plan:
            rows = trace(plan, bind_descriptors(seq, plan['descriptor_epoch']))
            ages = []
            for e in rows:
                p = e['producer']
                prior = {}
                for k, resource in e['resources'].items():
                    old = resource['previous']
                    if old is not None:
                        prior[k] = dict(distance=p-seq[old]['last_reader'] if k != 'gr' else p-old,
                                        drains=sum(x['drain'] for x in seq[old:p]))
                ages.append(dict(since=prior, readers=len(e['consumers']),
                                 lead=e['first_read']-p-1,
                                 crosses=sum(x['drain'] for x in seq[p:e['first_read']])))
            record.update(history=rows, ages=ages)
            raw.update(lead=sum(x['lead'] for x in ages), crosses=sum(x['crosses'] for x in ages))
            for kind in ('local', 'tr', 'gr'):
                raw[kind+'_recurrences'] = sum(kind in x['since'] for x in ages)
        ranks.append(raw)
        details.append(record)
    peak = {k: max(row[k] for row in ranks) for k in ranks[0]}
    return dict(max_rank=peak, ranks=ranks, details=details, placement=plan.get('reserved'),
                hole=plan['tail']-plan['reserved'] if 'tail' in plan else None,
                linked=instructions, tile=plan['tile'], aggregate=sum(r['bytes'] for r in ranks))


def score(record, coefficients=None):
    """Relative-only count baseline. The caller can fit extra costs on training data."""
    v = record['max_rank']
    values = {**v, 'streams': record['aggregate']}
    if record['linked']:
        values.update(record['linked'])
    coefs = coefficients or dict(operations=1, drains=1, bytes=1/65536)
    require(all(key in values and values[key] is not None for key in coefs),
            'unavailable feature at this stage')
    return sum(rate*values[key] for key, rate in coefs.items())


_POOLS = ('local', 'tr', 'gr')


def _key(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def intervals(events, spec):
    """Canonical, rank-local, pre-placement footprint, including epoch resets.

    This is a signature of demand. Assignment, descriptor generation checks
    and linked-code comparisons still operate on the actual choices.
    """
    require(colorable(events, spec), 'unreleased weight')
    prior = {}
    rows = []
    for e in events:
        if e['kind'] != 'weight':
            continue
        start, end = e['issue'], e['release_boundary']
        users = e['consumers']
        require(users and max(users) == e['last_reader'] and events[end]['drain']
                and all(events[i]['inputs'][1] == start for i in users), 'weight users')
        ids, gaps = [], []
        for pool in _POOLS:
            number = choice(spec[pool], e['iteration'])
            prev = prior.get((pool, number))
            if prev is not None:
                require(prev <= e['wait_before'] < start, 'missing resource drain')
            gaps.append(None if prev is None else start-prev)
            ids.append(number)
            prior[pool, number] = end
        rows.append(dict(rank=e['rank'], epoch=e['epoch'], column=e['iteration'],
                         phase=e['phase'], rect=e['rect'], issue=start, users=users,
                         last=max(users), release=end, classes=ids, gaps=gaps))
    require(rows and events[-1]['drain'], 'missing terminal drain')
    return rows


def _structure(row, comparison):
    o = row['options']
    if comparison:
        # Reproduce the pre-existing family quota, including its grid collapse.
        return _key([row['tile'], o['keep'], o['wave'],
                     o.get('n_pipeline', {}).get('after_nt'), o['cluster'][0]])
    opt = {k: v for k, v in o.items() if k not in ('binding', 'n_pipeline')}
    return _key([row['tile'], opt, o.get('n_pipeline', {}).get('after_nt')])


def _order(row):
    o = row['options']
    cut = o.get('n_pipeline', {}).get('after_nt')
    return (row['score'], tuple(-x for x in row['tile']), o['groups'],
            -o['cluster'][0], -o['wave'], cut if cut is not None else -1, _key(o))


def select(rows, beam, *, comparison=False):
    """Reserve structure seats first. Rotate representatives only inside exact ties."""
    require(type(beam) is int and beam > 0, 'beam')
    families, aliases = defaultdict(list), defaultdict(list)
    for r in sorted((r for r in rows if 'score' in r and 'reason' not in r), key=_order):
        identity = (_structure(r, False), r.get('access_key'))
        aliases[identity].append(r)
        if len(aliases[identity]) == 1:
            families[_structure(r, comparison)].append(r)
    quota = sorted(families.values(), key=lambda f: _order(f[0]))
    picks, log, seen = [], [], Counter()
    while len(picks) < beam and quota:
        for bucket in quota:
            if len(picks) == beam:
                break
            best = bucket[0]
            tied = [r for r in bucket if r['score'] == best['score'] and
                    _structure(r, False) == _structure(best, False)]
            def preference(r):
                pattern = tuple(r.get('effective', ()))
                # Start with controls and single-axis changes. Resource costs
                # are untouched. Age and fanout disambiguate equivalent coverage.
                return (seen[pattern], sum(pattern), -r.get('min_gap', 0),
                        -r.get('fanout', 0), _order(r))
            chosen = min(tied, key=preference)
            key = tuple(chosen.get('effective', ()))
            log.append(dict(seat=len(picks), family=_structure(chosen, comparison),
                            fresh=not seen[key], pattern=list(key), delta=chosen['score']-best['score'],
                            quota=len(tied), displaced=best['options'] if chosen is not best else None,
                            reason='coverage in tied structure' if len(tied)>1 else 'structural rank'))
            seen[key] += 1
            bucket.remove(chosen)
            picks.append(chosen)
        quota = [f for f in quota if f]
    audit = dict(seats=log, classes=len(seen),
                 aliases=[[r['options'] for r in v] for v in aliases.values() if len(v)>1],
                 clipped=sum(map(len, families.values())))
    return picks, audit


def propose(op, shape, ranks, tiles, *, native, max_proposals, beam,
            available=(2, 2, 2), budget=None, coefficients=None, comparison=False):
    """Generate legal reuse windows before placement. Keep diverse near ties."""
    require(0 < beam <= max_proposals, 'search limits')
    require(type(ranks) is int and ranks in (1, 2, 4), 'work items')
    log = []
    domain = product(tiles, [d for d in (1, 2, 4) if d <= ranks],
                     (8, 4, 2), ('X', 'none'), (4, 2))
    stopped = False
    for tile, groups, a, keep, wave in domain:
        if len(log) >= max_proposals:
            stopped = True
            break
        h, w, k = tile
        if native and k != shape[2]:
            log.append(dict(tile=tile, reason='iteration emitter requires full K'))
            continue
        if wave > a or shape[0] % (h*a*groups) or shape[1] % (w*(ranks//groups)):
            continue
        direct = h > 128 or w > 256
        if native and (keep != 'X' or direct and wave != 4):
            continue
        if not native and (direct or h > 128):
            continue
        args = dict(groups=groups, cluster=[a, 1], keep=keep, order='row', defer=True)
        if native:
            args.update(direct=direct)
        elif op == 'w8a16':
            args.update(assembly='vector')
        try:
            p = panel_graph(op, shape, tile, ranks, **args)
            arrange(p, wave, 1)
            p['output_leases'] = output_leases(p, wave, wave)
            if not native:
                p['join_source'] = 'typed-subview'
            verify_panels(p)
        except ValueError as exc:
            log.append(dict(tile=tile, args=args, reason=str(exc)))
            continue
        for cut in ([None, a//2, a] if native and p['loops'][1] > 1 else [None]):
            for binding in candidates(cut, available) if native else [None]:
                if len(log) >= max_proposals:
                    stopped = True
                    break
                option = dict(args, wave=wave, ahead=1, merge=wave)
                g = p.copy()
                if native:
                    versions = 1+int(binding['local'] == 1 and p['loops'][1] > 1)
                    if versions == 1 and binding['local']:
                        continue
                    window = dict(versions=versions, after_nt=cut)
                    option.update(n_pipeline=window, binding=binding, layout=2, slots_out=wave)
                    g.update(n_pipeline=schedule_iterations(p, **window), binding=binding)
                    floor = (a*h*k*2+versions*w*k*2+(4*a+2*wave)*h*w)//64
                else:
                    floor = ((a if keep == 'X' else 1)*h*k*2+w*k*2+4*wave*h*w)//64
                    option['pipeline'] = True
                row = dict(tile=list(tile), options=option, lower_bound=floor)
                log.append(row)
                if budget is not None and floor > budget:
                    row['reason'] = 'static local storage bound'
                    continue
                rec = features(g)
                row.update(projected=rec['max_rank'], score=score(rec, coefficients))
                if native:
                    rows = [r['intervals'] for r in rec['details']]
                    first = rows[0]
                    row.update(
                        access_key=sha256(_key(rows).encode()).hexdigest(),
                        effective=[int(any(e['classes'][i] for e in first)) for i in range(3)],
                        fanout=max(len(e['users']) for e in first),
                        min_gap=min((g for e in first for g in e['gaps'] if g is not None), default=0))
            if stopped:
                break
        if stopped:
            break
    picks, audit = select(log, beam, comparison=comparison)
    return dict(shortlist=picks, proposals=log, truncated=stopped or audit['clipped']>0,
                generation_truncated=stopped, selection=audit)


def replay(shortlist, lower, *, budget, coefficients=None, available=(2, 2, 2)):
    """Rebind after actual assignment. Every attempt re-enters the real lowerer."""
    result, rejected, seen = [], [], set()
    require(type(budget) is int and budget >= 0, 'replay limits')
    todo = [(r, r['options']) for r in shortlist]
    while todo:
        trial, option = todo.pop(0)
        identity = (tuple(trial['tile']), _key(option))
        if identity in seen:
            continue
        if len(seen) >= budget:
            return result, rejected, True
        seen.add(identity)
        cfg = option.get('binding')
        if cfg and any(v and lim == 1 for v, lim in zip(
                (cfg['local'], cfg['tr'], cfg['gr']), available)):
            rejected.append((identity, 'resource unavailable'))
            continue
        try:
            plan, signature = lower(trial['tile'], option)
            rec = features(plan)
            value = score(rec, coefficients)
        except ValueError as exc:
            rejected.append((identity, str(exc)))
            continue
        result.append(dict(options=option, tile=trial['tile'], score=value,
                           physical=signature, metrics=rec))
        if option is trial['options'] and 'binding' in plan:
            # Try separating a shared bank. Otherwise try reducing the
            # register recurrence without changing the placement.
            cfg = plan['binding']
            if cfg['local'] == 1:
                bank = plan['problem']['bank_size']
                key, = [k for k in plan['addresses'] if '_v1' in k]
                if plan['addresses'][key] % bank:
                    todo.append((trial, dict(option, weight_layout='separate_bank')))
            elif plan['loops'][1] > 1 and available[1] > 1:
                todo.append((trial, dict(option, binding=dict(cfg, tr=1-cfg['tr']))))
    return sorted(result, key=lambda r:r['score']), rejected, False


def alternatives(op, shape, ranks, shortlist, *, budget, coefficients=None):
    """Refine a typed beam using its input producers and consumers.

    Keep the counterfactual with its parent. No backend register control
    is presumed. A shorter preparation window can be selected when the
    original candidate needs more storage than an actual allocation permits.
    """
    require(budget > 0, 'alternatives budget')
    result, errors, visited = [], [], set()
    for parent in shortlist:
        tile, opt = parent['tile'], parent['options']
        require('n_pipeline' not in opt, 'typed beam')
        opts = {k: v for k, v in opt.items() if k not in
                ('pipeline', 'wave', 'ahead', 'merge', 'stagger')}
        seed = panel_graph(op, shape, tile, ranks, **opts)
        shared = any(e['kind'] == 'dequant' and len(e['users']) > 1
                     for e in seed['nodes'])
        allow_reload = shared and opts.get('assembly') == 'vector' and opts['keep'] != 'W'
        # A two-column panel can prepare the following column before draining.
        variants = [dict(merge=1, ahead=0)]
        if allow_reload:
            variants.append(dict(merge=1, ahead=0, cache='reload'))
        if opt['wave'] >= 3:
            variants.append(dict(merge=1, ahead=0, stagger=True))
        if opt['cluster'][0] > 1 and shape[1] % (2*tile[1]*(ranks//opt['groups'])) == 0:
            for ahead in (0, 1):
                variants.append(dict(cluster=[opt['cluster'][0]//2, 2],
                                     wave=1, ahead=ahead, merge=1))
        variants.append(dict(merge=opt['wave']))
        for changes in variants:
            q = dict(opt, **changes)
            key = (tuple(tile), repr(sorted(q.items())))
            if key in visited:
                continue
            if len(visited) >= budget:
                return result, errors, True
            visited.add(key)
            config = {k: v for k, v in q.items() if k not in
                      ('pipeline', 'wave', 'ahead', 'merge', 'stagger')}
            try:
                g = panel_graph(op, shape, tile, ranks, **config)
                arrange(g, q['wave'], q['ahead'], stagger=q.get('stagger', False))
                if q['merge'] > 1:
                    g.update(output_leases=output_leases(g, q['merge'], q['merge']),
                             join_source='typed-subview')
                verify_wave(g)
                rec = features(g)
            except ValueError as exc:
                errors.append(dict(options=q, reason=str(exc)))
                continue
            result.append(dict(options=q, tile=tile, score=score(rec, coefficients),
                               projected=rec['max_rank'], shared_input=shared))
    return result, errors, False


def refine_window(op, shape, ranks, observations, *, native, limit,
                  available=(2, 2, 2), coefficients=None):
    """Propose neighbors of the best screened schedules.

    Input rows contain an emitted tile and options, a physical identity,
    and an aligned vector of screening durations. The score ranks proposals
    within a parent. A proposal still needs placement and instruction checks.
    """
    require(type(limit) is int and limit > 0 and observations, 'feedback domain')
    observed, signatures = set(), set()
    ordered = []
    count = None
    for row in observations:
        durations = row['durations']
        ident = row['physical']
        require(row['phase'] == 'B1' and isinstance(ident, str) and ident
                and ident not in observed and durations and all(
                    type(t) is int and t > 0 for t in durations), 'feedback scope')
        require(count is None or count == len(durations), 'unpaired feedback')
        count = len(durations)
        t = sorted(durations)
        ordered.append((t[(count-1)//2]+t[count//2], ident, row))
        observed.add(ident)
        signatures.add(_key([row['tile'], row['options']]))

    def neighbors(o, graph):
        if native:
            if graph['loops'][1] > 1:
                for pos in range(1, o['cluster'][0]+1):
                    for b in candidates(pos, available):
                        yield dict(o, binding=b, n_pipeline=dict(versions=2, after_nt=pos))
            for b in candidates(None, available):
                if graph['loops'][1] == 1 and b['local']:
                    continue
                x = dict(o, binding=b, n_pipeline=dict(versions=1+b['local'], after_nt=None))
                if not b['local']:
                    x.pop('weight_layout', None)
                yield x
        else:
            # Output grouping and preparation distance affect the lifetime
            # of a cached panel. Rebuild the graph for every change.
            for group in (ranks, ranks//2, 1):
                if not group or ranks % group:
                    continue
                for depth, width in product((8, 4, 2), (4, 2)):
                    if depth < width:
                        continue
                    for merge, pipeline in product((width, 1), (True, False)):
                        yield dict(o, groups=group, cluster=[depth, 1], wave=width,
                                   ahead=min(1, o.get('ahead', 0)), merge=merge,
                                   pipeline=pipeline)

    proposals, rejected = [], []
    for median2, identity, parent in sorted(ordered):
        tile, options = parent['tile'], parent['options']

        def rebuild(o):
            policy = {k: v for k, v in o.items() if k not in
                      ('wave', 'ahead', 'merge', 'stagger', 'pipeline', 'layout',
                       'weight_layout', 'n_pipeline', 'binding', 'slots_out')}
            g = panel_graph(op, shape, tile, ranks, **policy)
            arrange(g, o['wave'], o.get('ahead', 0), stagger=o.get('stagger', False))
            if o['merge'] > 1:
                g['output_leases'] = output_leases(g, o['merge'], o['merge'])
                if not native:
                    g['join_source'] = 'typed-subview'
            if native:
                g.update(binding=o['binding'], n_pipeline=schedule_iterations(
                    g, **o['n_pipeline']))
            verify_wave(g)
            return g

        candidates_for_parent = []
        for option in neighbors(options, rebuild(options)):
            sig = _key([tile, option])
            if sig in signatures:
                continue
            signatures.add(sig)
            trial = dict(options=option, tile=tile, parent=identity, twice_median=median2)
            try:
                record = features(rebuild(option))
                trial.update(projected=record['max_rank'], score=score(record, coefficients))
            except ValueError as exc:
                rejected.append(dict(trial, reason=str(exc)))
                continue
            candidates_for_parent.append(trial)
        proposals.extend(sorted(candidates_for_parent, key=lambda p: (p['score'], _key(p['options']))))
    return dict(shortlist=proposals[:limit], proposals=proposals, rejected=rejected,
                clipped=max(0, len(proposals)-limit))
