# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Native-replayed schedule and placement search for the isolated RV experiment."""
from .rv_contracts import digest
from .rv_stream_plan import require
from .rv_stream_hierarchy import prepare
from .rv_stream_timeline import shared_trace, order_layouts


def proposals(base, rows, cols, width):
    """Generate diverse ready orders before ranking physical allocations."""
    local = rows // 64 // base['cores']
    require(base['version'] == 3 and local > 0, 'frontier domain')
    streams = [[1,1,1], [2,1,1], [1,2,2], [2,2,2], [3,2,2]]
    partitions = [('linear', 2, False, False), ('cyclic', 1, False, False),
                  ('group', max(1,local//2), False, False),
                  ('linear', 2, True, True)]
    for i, versions in enumerate(streams):
        if max(versions)>local:
            continue
        for j, method in enumerate(('critical', 'modulo', 'fifo', 'adaptive')):
            if method == 'adaptive' and local > 8:
                continue
            mode, group, shift, rev = partitions[(i+j)%len(partitions)]
            if base.get('fixed_partition'):
                mode, group = base['distribution'], base.get('group', 2)
                shift, rev = base['rotate'], base.get('reverse_odd', False)
            p = dict(base, method=method, distribution=mode, group=group, rotate=shift,
                     buffers=versions, reverse_odd=rev, prefetch=max(versions))
            h = prepare(rows, cols, width, p)
            total = h['search']['legal_exchanges']
            yield p, h
            for ordinal in sorted({1, (total+1)//2, total}):
                if 0 < ordinal <= total:
                    candidate = dict(p, exchange=ordinal)
                    yield candidate, prepare(rows, cols, width, candidate)


def structure(h):
    return digest([h['ownership']['tiles'], h['events'], h['local']['versions'],
                   h['local']['depth'], h['policy']['separate'], h['policy']['strict']])


def explore(base, rows, cols, width, replay):
    """Bounded multi-start replay. A cycle only removes the repeated point."""
    proposed = 0
    unique = {}
    scenarios = ('private', 'direction', 'shared', 'fluid')
    for policy, h in proposals(base, rows, cols, width):
        proposed += 1
        key = structure(h)
        if key in unique:
            continue
        times = [shared_trace(h,width,m)['total'] for m in scenarios]
        total = sum(times)+max(times)
        unique[key] = (total, policy, h, times)
    ranked = sorted(unique, key=lambda k:(unique[k][0], sum(unique[k][1]['buffers']), k))
    remaining = list(ranked)
    history, scores, seen, failures = [], [], set(), []
    count = base.get('breadth', 4)
    require(type(count) is int and 2<=count<=12, 'frontier bound')
    for _ in range(count):
        if not remaining:
            break
        key = remaining.pop(0)
        cost, proposal, sub, times = unique[key]
        # First call replays the selected low-pressure layout. A second call
        # deliberately explores a different feasible physical assignment.
        original = None
        for attempt in range(2):
            if attempt:
                layouts = original['layout']
                if len(layouts['layouts']) < 2:
                    break
                proposal = dict(proposal, placement=layouts['ranked'][1])
            try:
                doc, assigned = replay(proposal)
            except ValueError as exc:
                failures.append([key, str(exc)])
                break
            require(structure(doc['regions']) == key, 'native order changed')
            layout = doc['layout']
            addr = doc['addresses']
            signature = digest([key,addr])
            if signature in seen:
                continue
            seen.add(signature)
            if not attempt:
                original = doc
            pressure = layout['scores'][layout['chosen']]
            # Penalize bank overlap in the same tick units as service.
            score = int(cost + pressure) if int(cost) == cost else float(cost + pressure)
            ix = len(history)
            history.append(dict(native=doc['assigned'], addresses=addr,
                                structure=key, events=doc['regions']['events'],
                                policy=proposal, actual=score, tail=doc['tail'],
                                pressure=pressure, time=[str(t) for t in times],
                                rank=layout['ranked'].index(layout['chosen'])))
            scores.append((score, doc['tail'], ix, doc, assigned))
        if original is not None:
            # Score remaining orders on this actual placement only when
            # allocation identities match. Keep all other legal neighbors.
            def rerank(k):
                score, p, other, _ = unique[k]
                if p['buffers']==proposal['buffers']:
                    view = order_layouts([original['addresses']], other, width,
                                         original['problem'])
                    score += view['scores'][0]
                return score, k
            remaining.sort(key=rerank)
    require(scores, 'no native allocation')
    _, _, chosen, doc, mod = min(scores)
    doc['joint'] = dict(format='frontier-v1', proposed=proposed, unique=len(unique),
                        native=len(seen), failures=failures, history=history, chosen=chosen,
                        scenarios=list(scenarios), input_policy=base, tie='tail then replay',
                        stop='BOUNDED' if remaining else 'neighborhood exhausted')
    return doc, mod
