# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Optional prefix search restricted to orders with a panel lowering.

A frontier is a prefix of complete, previously verified logical schedules.
The backend is still responsible for allocation and the final issue trace.
This search never invents waits, releases or instructions.
"""
from collections import defaultdict
from .rv_contracts import digest
from .rv_stream_plan import require
from .rv_stream_queue import replay, _rank


def _symbol(event):
    """Do not identify nodes by their position in one particular order."""
    return (event['kind'], event.get('epoch'), event.get('iteration'),
            event.get('operation'), event.get('role'), str(event.get('rect')),
            event.get('slot'), str(event.get('registers')), str(event.get('span')),
            event.get('count'))


def _state(graph, timeline, count):
    if not count:
        return {}
    rows = graph['events']
    point = timeline[count-1]['accept']
    active, waiting, slots = [], [], {}
    for i, t in enumerate(timeline[:count]):
        e = rows[i]
        if t['publish'] > point:
            waiting.append((i, t['publish']-point))
        if t['return'] > point:
            active.append((i, e['kind'], t['return']-point, t['finish']-point))
        if e.get('registers'):
            slots.update(dict(e['registers']))
    return dict(at=point, pending=waiting, credits=active, registers=slots,
                live=[(i, e.get('span'), e.get('release'))
                      for i, e in enumerate(rows[:count])
                      if e.get('span') and (e.get('release') is None or e['release'] >= count)])


def choose_window(variants, profiles, *, beam=8, limit=4096):
    """Choose a common-template order using exact suffix lookahead.

    Use complete simulations for the small set of backend encodable cuts.
    At a fork, keep all equal-prefix schedules attached to their own full
    continuations. A state is never merged just because it has the same set
    of issued nodes. Branch scores are minima over *feasible continuations*
    of a single order across scenarios, not independent per-scenario minima.
    """
    require(profiles and type(limit) is int and 0 < limit <= 4096 and
            type(beam) is int and 1 <= beam <= 32, 'bounded search')
    rows, source, paths, nominal = {}, {}, {}, {}
    truncated = False
    for number, (choice, graphs) in enumerate(variants):
        if number == limit:
            truncated = True
            break
        require(graphs and all(g.get('execution_allowed') is False for g in graphs),
                'prediction only')
        key = digest([choice, graphs])
        if key in rows:
            continue
        traces = [replay(graphs, p) for p in profiles]
        rows[key] = dict(key=key, options=choice, costs=[t['cost'] for t in traces])
        nominal[key] = traces
        source[key] = graphs
        paths[key] = [tuple(_symbol(e) for e in g['events']) for g in graphs]
    if not rows:
        return dict(attempts=0, orders=[], decision_log=[], reason='empty pool',
                    execution_allowed=False)
    ranked = _rank(list(rows.values()))
    rank = {r['key']: i for i, r in enumerate(ranked)}
    def token(k, j):
        return tuple(p[j] if j < len(p) else None for p in paths[k])
    front, history = [tuple(rank)], []
    for j in range(max(len(p) for g in paths.values() for p in g)):
        new = []
        for keys in front:
            if len(keys) == 1:
                new.append(keys)
                continue
            groups = defaultdict(list)
            for k in keys:
                groups[token(k, j)].append(k)
            if len(groups) > 1:
                branches = sorted(groups.values(), key=lambda group: rank[group[0]])
                selected = branches[0][0]
                history.append(dict(step=j, choice=selected, alternatives=[
                    dict(symbol=token(g[0], j), best=g[0], candidates=len(g),
                         regret=rows[g[0]]['regret'], costs=rows[g[0]]['costs'])
                    for g in branches], frontier=[
                        [_state(g, v, min(len(v), j)) for g, v in
                         zip(source[selected], record['windows'])]
                        for record in nominal[selected]]))
            new.extend(tuple(a) for a in groups.values())
        new.sort(key=lambda group: rank[group[0]])
        truncated |= len(new) > beam
        front = new[:beam]
        if all(len(g) == 1 for g in front):
            break
    return dict(orders=[rows[g[0]] for g in front], attempts=len(rows),
                same_issue_stream=[list(g) for g in front if len(g) > 1],
                decision_log=history, reason='BOUNDED' if truncated else 'exhaustive',
                execution_allowed=False)


def rebind(choices, profiles, lower_and_check, *, attempts=64, beam=8):
    """Rerank from the actual allocated graphs, keeping all rejected proposals."""
    require(type(attempts) is int and 0 < attempts <= 64, 'replay limit')
    accepted, rejected, traces = [], [], []
    for order in choices['orders'][:attempts]:
        try:
            graphs, witness = lower_and_check(order['options'])
            require(witness and graphs and all(g['execution_allowed'] is False for g in graphs),
                    'missing projection')
            accepted.append((order['options'], graphs))
            traces.append(dict(before=order['key'], after=digest([order['options'], graphs]),
                               witness=witness))
        except ValueError as exc:
            rejected.append(dict(key=order['key'], reason=str(exc)))
    return dict(search=choose_window(accepted, profiles, beam=beam),
                rejected=rejected, replay=traces, attempts=len(accepted)+len(rejected))
