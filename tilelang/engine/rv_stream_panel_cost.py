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


def _rolled(graph, rank):
    """Join output leases at their emitted position, before numbering issues."""
    from .rv_stream_panel_check import verify_output_lease, verify_wave
    if 'waves' in graph:
        verify_wave(graph)
    leases = graph.get('output_leases')
    if leases:
        # One-slot lease metadata is optional on the ordinary serial path.
        if leases['slots'] == 1:
            from .rv_stream_panels import output_leases
            require(leases == output_leases(graph), 'invalid single store')
        elif 'waves' not in graph:
            verify_output_lease(graph)
    packets = {b['logical'][0]: b for b in leases['bundles']} if leases else {}
    order = leases['issues'] if leases else graph['order']
    versions, events, latest, current = Counter(), [], {}, {}
    wait = -1
    for event in expand(dict(graph, order=order), rank):
        idx, i = event['id'], event['issue']
        group = packets.get(idx)
        logical = group['logical'] if group else [idx]
        inputs = event['deps']
        if group:
            inputs = [current[src] for src in group['sources']]
            event['rect'][1] = event['rect'][0] + group['height']
        part = 0
        key = event.get('slot')
        if event['kind'] == 'round' and leases:
            offset = leases['rotation'][idx]
            if leases['merge'] > 1:
                part = offset
                require(key in (None, 'out'), 'joined output slot')
            elif key is not None and leases['slots'] > 1:
                require(key == 'out'+str(offset), 'rotating output slot')
        loc = (key, part)
        local = key is not None and event['engine'] != 'store'
        for src in inputs:
            producer = events[src]
            if producer.get('slot') is not None:
                require(latest[producer['slot'], producer['part']] == src, 'stale source')
            producer['consumers'].append(i)
        event.update(logical=logical, template=idx, part=part, inputs=inputs, deps=inputs,
                     previous=latest.get(loc) if local else None, consumers=[],
                     wait_before=wait, generation=versions[loc], version=0,
                     drain=event['engine'] == 'store' and not graph.get('pipeline', False))
        events.append(event)
        for member in logical:
            current[member] = i
        if local:
            latest[loc] = i
            versions[loc] += 1
        if event['drain']:
            wait = i
    # A pipelined backend may have no internal drain. A missing release
    # boundary remains unknown and never authorizes physical reuse.
    boundary = None
    for event in reversed(events):
        if event['drain']:
            boundary = event['issue']
        event['completion_boundary'] = boundary
        last = max(event['consumers'], default=event['issue'])
        event.update(last_reader=last, release_boundary=events[last]['completion_boundary'],
                     visibility_required_by=min(event['consumers'], default=None))
    return events


def accesses(graph, rank):
    """One physical issue stream for cost, lifetime and traffic consumers."""
    slots = graph.get('addresses', {})
    if 'n_pipeline' in graph:
        from .rv_stream_iterations import iteration_events
        events = iteration_events(graph, rank, graph['n_pipeline'])
        for e in events:
            e.update(role=graph['nodes'][e['template']]['role'], deps=e['inputs'],
                     loop=e['epoch']*graph['loops'][1]+e['iteration'], id=e['template'])
    else:
        events = _rolled(graph, rank)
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
    drains = [[] for _ in ranks]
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
        cutoff = issued[r]
        if event['drain']:
            cutoff = max(ends[r].values()) + rates['wait']
            drains[r].append((idx, cutoff))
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
    # The last store already paid its drain. The wrapper is a separate
    # caller-specified cost, never an implicit second body fence.
    finish = [max(max(v.values()), d[-1][1] if d else 0) for v, d in zip(ends, drains)]
    return dict(rank=finish, drains=drains,
                cost=rates['launch']+max(finish)+rates.get('wrapper', 0),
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
