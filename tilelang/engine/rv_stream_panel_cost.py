# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Hypothetical service windows for explicit output-panel experiments.

Rates are caller-supplied rational costs, in a common unit. The scheduler
never uses a predicted completion to authorize a lifetime or a fence.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from heapq import heappop, heappush

from .rv_stream_panels import expand
from .rv_stream_plan import require


def accesses(graph, rank):
    """Translate SSA accesses to pitched byte rectangles and address leases."""
    slots = graph.get('addresses', {})
    if 'n_pipeline' in graph:
        from .rv_stream_iterations import iteration_events
        events = iteration_events(graph, rank, graph['n_pipeline'])
        for e in events:
            e.update(role=graph['nodes'][e['template']]['role'], deps=e['inputs'],
                     loop=e['epoch']*graph['loops'][1]+e['iteration'], id=e['template'])
    else:
        events = expand(graph, rank)
    for node in events:
        kind, role = node['engine'], node['role']
        p = node['rect']
        nr, nc = (1, p[1]-p[0]) if len(p) == 2 else (p[1]-p[0], p[3]-p[2])
        size = {'e4m3fn': 1, 'bf16': 2, 'fp16': 2, 'fp32': 4}[node['dtype']]
        volume = nr*nc
        if kind == 'matrix':
            volume *= p[5]-p[4]
        elif kind in ('load', 'store'):
            stride = graph['strides'][role]
            origin = p[0] if len(p) == 2 else p[0]*stride+p[2]
            node.update(base=origin*size, pitch=stride*size, row_bytes=nc*size, rows=nr)
            volume *= size
        address = slots.get(node.get('slot'))
        if address is not None and node.get('part', 0):
            address += node['part']*(nr//64)*nc*size
        yield dict(node, work=volume, address=address)


def timeline(graph, rates, model, *, coupled=False, shifts=None, field_cost=None):
    """Issue rank traces through dependency, port and operand availability queues.

    Directional and combined access use FCFS queues. The fluid scenario models
    concurrent access as processor sharing with dynamically split service.
    Per-rank issue is ordered. A store drains at the end of the output for
    the native path. For typed code the supplied completion markers apply.
    """
    require(model in ('private', 'directional', 'combined', 'fluid'), 'port hypothesis')
    require(all(type(v) is int and v >= 0 for v in rates.values()), 'integer rates')
    nr = graph['cores']
    shifts = shifts if shifts is not None else [0]*nr
    require(len(shifts) == nr and min(shifts) >= 0, 'rank offsets')
    ranks = [iter(accesses(graph, r)) for r in range(nr)]
    ends = [{} for _ in ranks]
    windows = [[] for _ in ranks]
    pending, active = [], {}
    ready, release, traffic = defaultdict(int), defaultdict(int), Counter()
    direction = {}
    issued = [0]*nr
    now = 0

    def enqueue(r, earliest):
        event = next(ranks[r], None)
        if event is None:
            return
        unit = event['engine']
        config = field_cost(r, event) if field_cost else int(unit != 'view')
        issued[r] = max(issued[r], earliest) + config*rates['setup'] + (unit != 'view')*rates['issue']
        deps = [ends[r][x] for x in event['deps']]
        reuse = release[r, event['address']] if event['address'] is not None else 0
        t = max(issued[r], max(deps, default=0), reuse, now if model == "fluid" else 0)
        heappush(pending, (t, r, event))

    def complete(r, event, begin, end):
        idx = event['issue']
        ends[r][idx] = end
        windows[r].append((idx, begin, end, event['address']))
        for dep in event['deps'] + [idx]:
            addr = windows[r][dep][3]
            if addr is not None:
                release[r, addr] = max(release[r, addr], end)
        fence = event['engine'] == 'store' and not graph.get('pipeline', False)
        cutoff = max(ends[r].values()) + rates['wait'] if fence else issued[r]
        enqueue(r, cutoff)

    for r, start in enumerate(shifts):
        enqueue(r, start)
    while pending or active:
        step = min(x[0] for x in active.values())*len(active) if active else None
        t = pending[0][0] if pending else now + step
        if active:
            t = min(t, now + step)
            require(t >= now, 'service epoch')
            portion = Fraction(t-now, len(active))
            now = t
            for r, rec in list(active.items()):
                rec[0] -= portion
                if not rec[0]:
                    _, event, begin = active.pop(r)
                    complete(r, event, begin, t)
            if not pending or pending[0][0] > t:
                continue
        if model == 'fluid':
            now = max(now, pending[0][0])
        t, r, e = heappop(pending)
        kind = e['engine']
        cost = rates.get(kind, 0)*e['work']
        if kind in ('load', 'store'):
            traffic[e['role']] += e['work']
            cost += rates['startup'] + rates['stride']*(e['rows']-1)*(e['pitch'] != e['row_bytes'])
            cost += rates['unaligned']*int(e['base'] % 128 != 0)
            if direction.get(r, kind) != kind:
                cost += rates['turn']
            direction[r] = kind
            if model == 'fluid':
                # One outstanding transfer per rank. This is a conservative
                # front-end assumption, not a requirement on the implementation.
                require(cost > 0 and r not in active, 'empty transfer')
                active[r] = [cost, e, now]
                continue
            port = (r, kind) if model == 'private' else (kind if model == 'directional' else 'dma')
        else:
            port = (r, 'math' if coupled and kind in ('vector', 'matrix') else kind)
        start = max(t, ready[port])
        ready[port] = start + cost
        complete(r, e, start, ready[port])
    finish = [max(v.values()) for v in ends]
    return dict(rank=finish, cost=rates['launch']+max(finish)+rates['wait'],
                windows=windows, bytes=dict(traffic), assumption=model)


def frontier(scored, budget, tolerance):
    """Retain near-tied mechanisms before taking further layouts within a family."""
    require(type(budget) is int and budget > 0 and tolerance >= 0 and scored, 'frontier budget')
    ordered = sorted(scored, key=lambda x: x['estimate'])
    cutoff = ordered[0]['estimate']*(1+tolerance)
    require(cutoff >= 0, 'negative time')
    seen, classes, first, rest = set(), set(), [], []
    for row in ordered:
        signature = row['implementation']
        if signature in seen:
            continue
        seen.add(signature)
        if row['estimate'] <= cutoff and row['family'] not in classes:
            first.append(row)
            classes.add(row['family'])
        else:
            rest.append(row)
    return (first+rest)[:budget], dict(proposals=len(scored), unique=len(seen),
                                       classes=len(classes), bounded=len(seen)>budget)
