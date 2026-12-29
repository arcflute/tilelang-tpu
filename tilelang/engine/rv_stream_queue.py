# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Optional queue predictions for verified issue streams.

Durations share one caller-defined unit. Completion, publication, queue
credits and the *predicted time of an existing* reuse proof are distinct.
Nothing here authorizes execution or elides an edge.
"""
import math
from collections import Counter, defaultdict
from statistics import median

from .rv_contracts import digest
from .rv_stream_plan import require


def _resource(kind, profile):
    return profile.get('groups', {}).get(kind, kind)


def _amount(e, rates):
    k = e['kind']
    if 'duration' in e:
        return e['duration']
    if k == 'config':
        return rates['setup'] if e['count'] is None else rates['config']*e['count']
    if k == 'view':
        return 0
    return rates[k]*e.get('work', 1)


def _valid(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def _compile(graphs, profile):
    rates = profile['rates']
    require(profile.get('schema') == 1 and _valid(rates['issue']) and
            _valid(rates['launch']), 'explicit profile required')
    require(profile.get('credit', 'finish') in ('start', 'finish', 'publish') and
            profile.get('condition', 'independent') in
            ('independent', 'prefix', 'snapshot', 'address', 'register') and
            profile.get('gate', 'start') in ('accept', 'start'), 'unknown semantics')
    for field in ('depth', 'slots'):
        require(all(type(n) is int and n > 0 for n in profile.get(field, {}).values()),
                'invalid resource capacity')
    for field in ('delay', 'interval'):
        require(all(_valid(n) for n in profile.get(field, {}).values()), 'time')
    require(all(_valid(n) and 0 < n <= 1 for n in profile.get('fractions', {}).values()),
            'contention rate')
    rows = {}
    for r, g in enumerate(graphs):
        require(g.get('execution_allowed') is False, 'prediction only')
        if g.get('backend_waits_unknown'):
            require(profile.get('assume_program_order') is True, 'unknown backend waits')
        since, boundary = [], None
        for j, e in enumerate(g['events']):
            key, k = (r, j), e['kind']
            require(e['index'] == j and all(type(i) is int and 0 <= i < j
                                            for _, i in e['edges']), 'cyclic or absent predecessor')
            u = _resource(k, profile)
            duration = _amount(e, rates)
            require(_valid(duration), 'missing service')
            issue = set()
            run = set()
            if boundary is not None:
                issue.add(boundary)
            for why, pred in e['edges']:
                if why == 'order':
                    continue
                dest = issue if why in ('fence', 'issue', 'release') else run
                dest.add((r, pred))
            mode = profile.get('condition', 'independent')
            if k == 'wait':
                run.update(since)
                since.clear()
            elif mode != 'independent' and k != 'config':
                extra = issue if profile.get('gate') == 'accept' else run
                for i in since:
                    a = rows[i]['event']
                    if a['kind'] == 'config':
                        continue
                    match = (a['kind'], k)
                    if mode == 'prefix' or (mode == 'snapshot' and
                                            list(match) in profile['directions']):
                        extra.add(i)
                    elif mode == 'register':
                        if set(a.get('regs', [])) & set(e.get('regs', [])):
                            extra.add(i)
                    elif mode == 'address':
                        if any(lo < b and hi > a0 for lo, hi in a.get('ranges', [])
                               for a0, b in e.get('ranges', [])):
                            extra.add(i)
            scope = 'shared' if u in profile.get('shared', ()) else r
            unit = scope, u
            queue = (scope, profile.get('queues', {}).get(u, u))
            rows[key] = dict(event=e, accept_edges=issue, run_edges=run, unit=unit,
                             q=queue, dur=duration, serial=k in ('config', 'wait'))
            if rows[key]['serial']:
                boundary = key
            if k != 'wait':
                since.append(key)
    return rows


def replay(graphs, profile, *, budget=1000000):
    """Advance to the next *actual* transition. Never reserve a future start."""
    rows = _compile(graphs, profile)
    rates = profile['rates']
    credit = profile.get('credit', 'finish')
    running, finishing, pending, live = {}, {}, [], set()
    trace, published, port = {}, set(), defaultdict(float)
    tokens, busy, peak = Counter(), Counter(), Counter()
    lost, saturated, work = Counter(), Counter(), Counter()
    front = {r: rates['launch'] for r, g in enumerate(graphs) if g['events']}
    pos = dict.fromkeys(front, 0)
    now, shared = rates['launch'], 0
    tickets = {}
    def depth(q):
        return profile.get('depth', {}).get(q[-1], math.inf)
    def settle(i, step):
        row = rows[i]
        trace[i][step] = now
        if step == credit:
            tokens[row['q']] -= 1
            trace[i]['return'] = now
    for _ in range(budget):
        for i in sorted(list(running)):
            if running[i] <= max(1e-12, math.ulp(now)*2):
                u = rows[i]['unit']
                del running[i]
                busy[u] -= 1
                settle(i, 'finish')
                finishing[i] = now+profile.get('delay', {}).get(u[-1], 0)
        for i in sorted(list(finishing)):
            if finishing[i] <= now:
                del finishing[i]
                settle(i, 'publish')
                published.add(i)
                live.remove(i)
        if len(published) == len(rows):
            break
        changed = False
        blocked = {}
        for r in sorted(list(front), key=lambda r: (front[r], r)):
            if front[r] > now:
                continue
            i = r, pos[r]
            row = rows[i]
            q = row['q']
            tickets.setdefault(i, now)
            if not row['accept_edges'] <= published:
                blocked[r] = 'issue dependency'
            elif profile.get('shared_front') and shared > now:
                blocked[r] = 'front'
            elif tokens[q] >= depth(q):
                blocked[r] = 'full '+str(q)
            else:
                unsettled = sum(x[0] == r for x in live) if row['event']['kind'] == 'wait' else None
                trace[i] = dict(prepare=front[r], attempt=tickets.pop(i), accept=now,
                                outstanding=unsettled, service=row['dur'])
                live.add(i)
                pending.append(i)
                tokens[q] += 1
                peak[q] = max(peak[q], tokens[q])
                pos[r] += 1
                front[r] = now+(0 if row['serial'] else rates['issue'])
                if profile.get('shared_front'):
                    shared = front[r]
                if (r, pos[r]) not in rows:
                    del front[r]
                changed = True
        heads = set()
        for i in pending.copy():
            row = rows[i]
            u, q = row['unit'], row['q']
            lane = (i[0],) if profile.get('ordered_head') else q
            if row['run_edges'] <= published:
                trace[i].setdefault('ready', now)
                if (lane not in heads and port[u] <= now and
                        busy[u] < profile.get('slots', {}).get(u[-1], 1)):
                    settle(i, 'start')
                    busy[u] += 1
                    running[i] = row['dur']
                    port[u] = now+profile.get('interval', {}).get(u[-1], 0)
                    work[u] += row['dur']
                    pending.remove(i)
                    changed = True
                    continue
            heads.add(lane)
        if changed:
            continue
        active = {rows[i]['unit'][-1] for i in running}
        speeds = {}
        for i in running:
            name = rows[i]['unit'][-1]
            speeds[i] = min([1]+[profile.get('fractions', {}).get(name+'+'+v, 1)
                                  for v in active if v != name])
        upcoming = [now+running[i]/s for i, s in speeds.items()]
        upcoming.extend(t for t in (*front.values(), *finishing.values(), shared) if t > now)
        upcoming.extend(port[rows[i]['unit']] for i in pending if port[rows[i]['unit']] > now)
        require(upcoming, 'no progress: unmet predecessor or resource gate')
        step = min(upcoming)-now
        require(step > 0 and math.isfinite(step), 'clock resolution')
        for i, speed in speeds.items():
            running[i] -= step*speed
        for q, count in tokens.items():
            if count == depth(q):
                saturated[str(q)] += step
        for r, why in blocked.items():
            lost[str(r)+' '+why] += step
        now += step
    else:
        raise ValueError('transition budget')
    result, ends = [], []
    for r, g in enumerate(graphs):
        spans = []
        for j, e in enumerate(g['events']):
            t = trace[r, j]
            k = e.get('release')
            require(k is None or (j <= k < len(g['events']) and
                                   g['events'][k]['kind'] == 'wait'), 'release witness')
            spans.append(dict(t, release=None if k is None else trace[r, k]['publish'],
                              competition=t['finish']-t['start']-t['service'],
                              residence=t['return']-t['accept']))
        result.append(spans)
        ends.append(max((x['publish'] for x in spans), default=rates['launch']))
    return dict(schema=1, prediction=True, cost=now, windows=result, rank=ends,
                peak={str(k): v for k, v in peak.items()}, saturated=dict(saturated),
                front_stalls=dict(lost), service={str(k): v for k, v in work.items()},
                critical_rank=ends.index(now) if ends else None)


def fit(records, assumptions, tolerance=0.01):
    """Fit a nonnegative scale and intercept by robust within-unit slopes.

    Each unit has equal weight. All times are in the caller's measurement unit.
    Holdouts and duplicate structures within a unit are rejected at the boundary.
    """
    require(records and assumptions and _valid(tolerance), 'calibration domain')
    groups = defaultdict(dict)
    for row in records:
        value, unit = row['time'], row['unit']
        key = digest(row['graphs'])
        require(row['split'] == 'train' and _valid(value) and value > 0
                and key not in groups[unit], 'leak or repeated structure')
        groups[unit][key] = row
    scores = []
    for p in assumptions:
        sets = [[(replay(r['graphs'], p)['cost'], r['time']) for r in rows.values()]
                for rows in groups.values()]
        slopes = []
        for data in sets:
            values = [(a-b)/(x-y) for x, a in data for y, b in data if x > y]
            if values:
                slopes.append(median(values))
        if slopes:
            scale = max(0, median(slopes))
        else:
            scale = 0
        fixed = max(0, median([median([a-scale*x for x, a in d]) for d in sets]))
        loss = []
        for data in sets:
            level = median([a for _, a in data])
            absolute = median([abs(a-fixed-scale*x) for x, a in data])
            contrast = [abs((a-b)-scale*(x-y)) for x, a in data for y, b in data if x != y or a != b]
            loss.append((absolute+median(contrast or [0]))/level)
        scores.append(dict(profile=p, scale=scale, fixed=fixed, loss=sum(loss)/len(loss),
                           informative=bool(slopes) and scale > 0))
    scores.sort(key=lambda x: (x['loss'], digest(x['profile'])))
    possible = [s for s in scores if s['loss'] <= scores[0]['loss']+tolerance]
    identified = len(possible) == 1 and possible[0]['informative']
    return dict(prediction=True, scores=scores, possible=possible, identified=identified,
                fallback=not identified)


def select(candidates, profiles, beam):
    """Re-score complete lowering options. Preserve all operands in the key."""
    require(profiles and type(beam) is int and 1 <= beam <= 32, 'profile and beam')
    rows = {}
    for opt, graphs in candidates:
        key = digest([opt, graphs])
        if key not in rows:
            times = [replay(graphs, p)['cost'] for p in profiles]
            rows[key] = dict(options=opt, key=key, costs=times)
    return _rank(list(rows.values()))[:beam]


def _rank(rows):
    if not rows:
        return []
    best = list(map(min, zip(*(r['costs'] for r in rows))))
    for row in rows:
        losses = [(a-b)/max(1e-12, b) for a, b in zip(row['costs'], best)]
        row['regret'] = sum(losses)/len(losses)+max(losses)
    return sorted(rows, key=lambda r: (r['regret'], r['costs'], r['key']))


def _project(tasks, order):
    rename = {}
    items = []
    for i in order:
        e = tasks[i]
        deps = [(kind, rename[j]) for kind, j in e['edges']]
        rename[i] = len(items)
        items.append(dict(e, index=rename[i], edges=deps, release=None))
    return dict(events=items, execution_allowed=False)


def schedule(graph, profiles, *, beam=8, proposals=4096):
    """Extend hard-edge-ready prefixes of an externally verified reorder window.

    Each extension replays the exact prefix. An optimistic dispatch heuristic
    charges the unissued suffix by remaining per-resource work. No two states
    merge based only on their set of ready tasks. A returned order still
    requires fresh lowering, placement and independent verification.
    """
    require(profiles and 1 <= beam <= 32 and 1 <= proposals <= 4096, 'search limits')
    tasks = {e['index']: e for e in graph['events']}
    require(graph.get('execution_allowed') is False and graph.get('window') == 1 and
            len(tasks) == len(graph['events']) and 0 < len(tasks) <= 128, 'verified window')
    prereq = {i: {p for _, p in e['edges']} for i, e in tasks.items()}
    require(all(ids <= tasks.keys() for ids in prereq.values()), 'missing edge')
    for i in sorted(tasks):
        if tasks[i]['kind'] == 'wait':
            prereq[i].update(j for j in tasks if j < i)
            for j in tasks:
                if j > i:
                    prereq[j].add(i)
    states, log, attempts, cut = [()], [], 0, False
    for step in range(len(tasks)):
        extensions = []
        for prefix in states:
            for i in sorted(tasks.keys()-set(prefix)):
                if not prereq[i] <= set(prefix):
                    continue
                if attempts >= proposals:
                    cut = True
                    break
                attempts += 1
                seq = (*prefix, i)
                head = _project(tasks, seq)
                scores, history = [], []
                for p in profiles:
                    sim = replay([head], p)
                    spans = sim['windows'][0]
                    mark = spans[-1]['accept']
                    floor = defaultdict(float)
                    for index in tasks.keys()-set(seq):
                        item = tasks[index]
                        u = _resource(item['kind'], p)
                        floor[u] += _amount(item, p['rates'])/p.get('slots', {}).get(u, 1)
                    for e, t in zip(head['events'], spans):
                        u = _resource(e['kind'], p)
                        floor[u] += max(0, t['finish']-max(mark, t['start']))/p.get('slots', {}).get(u, 1)
                    scores.append(max(sim['cost'], mark+max(floor.values(), default=0)))
                    history.append(dict(accept=mark, pending=[seq[j] for j, t in enumerate(spans)
                                                             if t['publish'] > mark],
                                        credits=[seq[j] for j, t in enumerate(spans)
                                                 if t['return'] > mark], stalls=sim['front_stalls']))
                extensions.append(dict(key=seq, costs=scores, frontier=history))
        if not extensions:
            return dict(orders=[], attempts=attempts, decision_log=log,
                        reason='BOUNDED' if cut else 'cyclic issue obligations')
        ranked = _rank(extensions)
        cut |= len(ranked) > beam
        states = [r['key'] for r in ranked[:beam]]
        log.append(ranked)
    return dict(orders=states, attempts=attempts, decision_log=log,
                reason='BOUNDED' if cut else 'exhaustive', execution_allowed=False)


def position_window(count, load_service, probe_service):
    """A chain of ordered transfers with a movable independent compute issue."""
    require(type(count) is int and 1 <= count <= 64, 'burst size')
    tasks = [dict(index=i, kind='load', duration=load_service,
                  edges=[('order', i-1)] if i else []) for i in range(count)]
    tasks.append(dict(index=count, kind='matrix', duration=probe_service,
                      edges=[('order', 0)]))
    return dict(events=tasks, window=1, execution_allowed=False)
