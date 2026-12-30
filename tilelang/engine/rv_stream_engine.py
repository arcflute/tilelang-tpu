# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Opt-in finite engine windows. Performance scenarios grant no lifetime rights."""
from collections import defaultdict

from .rv_stream_plan import require
from .rv_contracts import digest


def prepare(graph, *, fetch_after=None, prepare_before_store=False, distance=1,
            scale_after=None, dequant_after=None, motion=None):
    """Schedule a producer slice between current compute and output.

    Arguments are physical matrix ordinals within an N iteration. Tensor names
    are SSA versions. Physical reuse remains subject to backend revalidation.
    """
    if motion is not None:
        from .rv_stream_ready import interleave
        require(fetch_after is scale_after is dequant_after is None and
                distance == 1 and prepare_before_store is False, 'mixed control')
        return interleave(graph, motion)
    nodes = graph['nodes']
    a, b = graph['cluster']
    width = graph['loops'][1]
    require(graph['keep'] == 'X' and graph['walk'] == 'row' and b == 1
            and graph['panel'] is None and 0 < width <= 128 and
            graph['tile'][2] == graph['shape'][2], 'bounded row full reduction')
    require(type(distance) is int and distance == 1, 'two slots cannot protect three live turns')
    require(type(prepare_before_store) is bool and
            (fetch_after is None and not prepare_before_store or
             type(fetch_after) is int and 0 < fetch_after <= a), 'preparation window')
    issues = graph.get('output_leases', {}).get('issues', graph['order'])
    body = [i for i in issues if not nodes[i]['outer']]
    nt = [i for i in body if nodes[i]['engine'] == 'matrix']
    inputs = [i for i in body if nodes[i]['engine'] == 'load']
    require(len(nt) == a and len(inputs) > 0 and
            all(not nodes[i]['args'] for i in inputs), 'producer domain')
    split = scale_after is not None or dequant_after is not None
    if split:
        require(len(inputs) == 2 and type(fetch_after) is int and
                [nodes[i]['role'] for i in inputs] == ['W', 'scale'],
                'independent raw and scale pair')
        require(type(scale_after) is int and fetch_after <= scale_after <= a,
                'scale position')
        require(dequant_after is None or (prepare_before_store and
                type(dequant_after) is int and scale_after <= dequant_after <= a),
                'early result without both producers')
    first = body.index(nt[0])
    prefix = body[:first]
    require(set(inputs) <= set(prefix) and all(nodes[i]['engine'] != 'store' for i in prefix)
            and body[first:first+a] == nt, 'need a contiguous matrix wave')
    order = [[0, i] for i in issues if nodes[i]['outer']]
    seen = set(map(tuple, order))
    def emit(j, i):
        if (j, i) in seen:
            return
        require(all((0 if nodes[p]['outer'] else j, p) in seen for p in nodes[i]['args']),
                'issue before producer')
        seen.add((j, i))
        order.append([j, i])
    for j in range(width):
        for i in inputs + [n for n in prefix if n not in inputs]:
            emit(j, i)
        for pos, i in enumerate(nt, 1):
            emit(j, i)
            if j+1 < width:
                if pos == fetch_after:
                    for n in inputs[:1] if split else inputs:
                        emit(j+1, n)
                if pos == scale_after:
                    emit(j+1, inputs[1])
                if pos == dequant_after:
                    for n in prefix:
                        emit(j+1, n)
        if prepare_before_store and j+1 < width:
            for n in prefix:
                emit(j+1, n)
        for n in body[first+a:]:
            emit(j, n)
    require(len(order) == len(issues) + (width-1)*len(body), 'epoch cardinality')
    result = dict(schema=1, fetch_after=fetch_after, prepare_before_store=prepare_before_store,
                  distance=distance, sequence=order, requires_backend_check=True)
    if split:
        result.update(schema=2, scale_after=scale_after, dequant_after=dequant_after)
    return result


def windows(graph):
    """Enumerate legal cuts without assuming that distinct cuts survive lowering."""
    seen = set()
    for cut in [None]+list(range(1, graph['cluster'][0]+1)):
        for early in ([False, True] if cut else [False]):
            spec = prepare(graph, fetch_after=cut, prepare_before_store=early)
            key = digest(spec['sequence'])
            if key not in seen:
                seen.add(key)
                yield spec


def physical(graph, rank):
    """Resolve dependencies before moving definitions across N turns."""
    from .rv_stream_panel_cost import accesses
    from .rv_stream_iterations import bind_descriptors
    from .rv_stream_binding import trace
    rows = list(accesses(graph, rank))
    if 'descriptor_epoch' in graph:
        rows = bind_descriptors(rows, graph['descriptor_epoch'])
        if graph.get('binding'):
            trace(graph, rows)
    spec = graph.get('engine_window')
    if not spec:
        return rows
    args = (dict(motion=spec['motion']) if spec.get('schema') == 3 else
            {k: spec[k] for k in ('fetch_after', 'prepare_before_store', 'distance')})
    if spec.get('schema') == 2:
        require('scale_after' in spec and 'dequant_after' in spec, 'missing split cuts')
        args.update(scale_after=spec['scale_after'], dequant_after=spec['dequant_after'])
    require(prepare(graph, **args) == spec, 'changed issue window')
    old = {(r['loop'], r['id']): r for r in rows}
    width = graph['loops'][1]
    emitted, rename = [], {}
    for epoch in range(graph['loops'][0]):
        for turn, template in spec['sequence']:
            node = old[epoch*width+turn, template]
            require(all(i in rename for i in node['deps']), 'missing producer')
            deps = [rename[i] for i in node['deps']]
            num = len(emitted)
            for dep in deps:
                emitted[dep]['consumers'].append(num)
            rename[node['issue']] = num
            emitted.append(dict(node, issue=num, deps=deps, inputs=deps, consumers=[],
                                epoch=epoch, iteration=turn, drain=False, previous=None,
                                generation=turn, wait_before=None, completion_boundary=None,
                                release_boundary=None))
    require(len(rename) == len(emitted) == len(rows), 'incomplete window')
    for r in emitted:
        r.update(last_reader=max(r['consumers'], default=r['issue']),
                 visibility_required_by=min(r['consumers'], default=None))
    return emitted


def task_graph(graph, rank, *, linked=None):
    """Represent configuration, data and waits separately, retaining joined readers.

    Optional linked counts are configuration and wait counts per data issue.
    Unobserved backend completion obligations have no release timestamp.
    """
    rows = physical(graph, rank)
    require(rows and (linked is None or len(rows) == len(linked)), 'link cardinality')
    events, mapped, writes, readers = [], {}, [], defaultdict(set)
    sizes = {x['name']: x['size'] for x in graph.get('problem', {}).get('buffers', [])}
    width = graph.get('panel') or graph['loops'][0 if graph['walk'] == 'column' else 1]
    generations = {}
    def add(kind, row, edges, **meta):
        n = len(events)
        epoch, turn = divmod(row['loop'], width)
        events.append(dict(index=n, rank=rank, epoch=epoch, iteration=turn, issue=row['issue'],
                           box=graph['clusters'][rank][row['loop']],
                           template=row['id'], kind=kind, dtype=row['dtype'], rect=row['rect'],
                           operation=row['kind'], fragment=row.get('part'),
                           phase='startup' if not turn else 'drain' if turn+1 == width else 'steady',
                           edges=sorted(set(edges)), **meta))
        return n
    boundary = None
    for row in rows:
        i = row['issue']
        cfg, waits = (linked[i] if linked is not None else
                      (None, int(row['drain'] and graph['op'] == 'gemm')))
        require(type(waits) is int and waits >= 0 and
                (cfg is None or type(cfg) is int and cfg >= 0), 'nonnegative counts')
        controls = [] if boundary is None else [('fence', boundary)]
        raw = [('RAW', mapped[p]) for p in row['deps']]
        edges, span = [], None
        addr = row['address']
        if addr is not None and row['engine'] != 'store':
            length = sizes[row['slot']]
            if row['slot'] == 'out':
                length //= graph.get('output_leases', {}).get('merge', 1)
            span = (addr, addr+length)
            require(0 <= addr < span[1] <= graph['problem']['capacity'], 'local span')
            for (lo, hi), previous in writes:
                if lo < span[1] and addr < hi:
                    if (row['kind'] == 'accumulate_nt' and raw and
                            previous == raw[-1][1] and (lo, hi) == span):
                        require(events[previous]['kind'] == 'matrix' and
                                events[previous]['rect'][:4] == row['rect'][:4] and
                                events[previous]['rect'][5] == row['rect'][4] and
                                not readers[previous], 'invalid in-place accumulator')
                        continue
                    require(boundary is not None and previous < boundary and
                            all(r < boundary for r in readers[previous]), 'no reuse witness')
                    edges.append(('WAW', previous))
                    edges.extend(('WAR', r) for r in readers[previous])
        versions = row.get('descriptors')
        cfg_edges = list(controls)
        for reg, generation in versions or []:
            if reg in generations:
                old, last = generations[reg]
                require(generation in (old, old+1), 'skipped descriptor generation')
                if old != generation:
                    cfg_edges.append(('reconfigure', last))
            else:
                require(generation == 1, 'unbound descriptor')
        config = add('config', row, cfg_edges, count=cfg, registers=versions)
        event = add(row['engine'], row, raw+edges+[('config', config)], role=row['role'],
                    span=span, work=row['work'], generation=row['generation'], slot=row.get('slot'))
        mapped[i] = event
        for _, dep in raw:
            readers[dep].add(event)
        if span:
            writes.append((span, event))
        for reg, generation in versions or []:
            generations[reg] = generation, event
        for _ in range(waits):
            boundary = add('wait', row, [('drain', event)], scope='rank')
    last = None
    for event in reversed(events):
        if event['kind'] == 'wait':
            last = event['index']
        event['completion_boundary'] = last
    for num in mapped.values():
        event = events[num]
        uses = sorted(readers[num])
        final = max(uses, default=num)
        event.update(readers=uses, last=final, visible_by=min(uses, default=None),
                     release=events[final]['completion_boundary'])
    return dict(schema=1, events=events, execution_allowed=False,
                evidence='linked counts' if linked is not None else 'plan',
                backend_waits_unknown=linked is None and graph['op'] != 'gemm')


def simulate(graphs, rates, *, shared=False, duplex=True, fused=False, prefix=False,
             descriptor=True, overlap=True):
    """Hypothetical FCFS resources. All rates are explicit, in one common unit.

    Shared resources arbitrate on readiness. The next front-end issue cannot
    be dispatched until predecessors have obtained an execution appointment.
    """
    from heapq import heappop, heappush
    import math
    require(graphs and all(type(x) in (float, int) and x >= 0 and math.isfinite(x)
                           for x in rates.values()), 'invalid scenario')
    clocks = defaultdict(float)
    work = defaultdict(float)
    bars = [{} for _ in graphs]
    done = [{} for _ in graphs]
    front = [rates['launch']]*len(graphs)
    back = front.copy()
    pending = []
    def push(r, i):
        if i == len(graphs[r]['events']):
            return
        e = graphs[r]['events'][i]
        kind = e['kind']
        predecessors = [front[r]]
        for edge, src in e['edges']:
            if edge == 'reconfigure' and not descriptor:
                continue
            predecessors.append(done[r][src])
        if kind == 'wait' or not overlap or prefix:
            predecessors.append(back[r])
        ready = max(predecessors)
        heappush(pending, (ready, r, i))
    for r in range(len(graphs)):
        push(r, 0)
    while pending:
        ready, r, i = heappop(pending)
        e = graphs[r]['events'][i]
        kind = e['kind']
        engine = kind
        if not duplex and kind in ('load', 'store'):
            engine = 'dma'
        if fused and kind in ('vector', 'matrix'):
            engine = 'compute'
        unit = ('all' if shared and kind in ('load', 'store') else r, engine)
        issue = front[r]
        if kind == 'config':
            issue = ready
            count = e['count']
            duration = rates['setup'] if count is None else rates['config']*count
        elif kind == 'wait':
            duration = rates['wait']
        elif kind == 'view':
            duration = 0
        else:
            duration = rates[kind]*e['work']
        start = max(ready, clocks[unit])
        end = start+duration
        clocks[unit] = done[r][i] = end
        work[unit] += duration
        front[r] = end if kind in ('config', 'wait') else issue+rates['issue']
        bars[r][i] = dict(issue=issue, start=start, finish=end,
                          idle=start-clocks.get(('prior', unit), rates['launch']),
                          stall=max(0, back[r]-issue) if kind == 'wait' else 0)
        clocks['prior', unit] = end
        back[r] = max(back[r], end)
        push(r, i+1)
    summary = []
    for graph, trace in zip(graphs, bars):
        for e in graph['events']:
            k = e.get('release')
            trace[e['index']]['release'] = trace[k]['finish'] if k is not None else None
        summary.append(_intervals(graph['events'], trace, rates['launch']))
    return dict(prediction=True, limits=summary, cost=max(back), rank=back, windows=bars,
                service_floor=max(work.values()), total_service=sum(work.values()),
                engine_load=sorted((str(k), v) for k, v in work.items()))


def nominate(candidates, scenarios, limit, *, max_proposals=4096):
    """Rank the bounded pool by worst scenario regret, retaining distinct timings.

    Candidates are lowering options and task graphs. Canonical keys include
    the resources and coordinates actually selected. No candidate IDs enter
    the predictions. Duplicate inputs never consume additional beam seats.
    """
    require(0 < limit <= max_proposals and scenarios, 'empty search budget')
    rows = {}
    for i, (opt, graphs) in enumerate(candidates):
        if i >= max_proposals:
            break
        key = digest([opt, graphs])
        if key not in rows:
            costs = [simulate(graphs, **args)['cost'] for args in scenarios]
            require(min(costs) > 0, 'empty service hypothesis')
            rows[key] = dict(options=opt, costs=costs, key=key)
    if not rows:
        return []
    best = list(map(min, zip(*(r['costs'] for r in rows.values()))))
    for row in rows.values():
        row['regret'] = max(c/b-1 for c, b in zip(row['costs'], best))
    return sorted(rows.values(), key=lambda r: (r['regret'], r['costs'], r['key']))[:limit]


def _intervals(events, trace, launch):
    """Finite-window resource and reuse delays, not steady-state guarantees."""
    starts, ends = {}, {}
    waiting, reuse = 0, []
    loads = defaultdict(float)
    for event in events:
        i = event['index']
        span = trace[i]
        kind = event['kind']
        waiting += span['stall']
        if kind in ('config', 'wait'):
            continue
        tick = event['epoch'], event['iteration']
        starts.setdefault(tick, span['issue'])
        ends[tick] = max(ends.get(tick, launch), span['finish'])
        loads[kind] += span['finish']-span['start']
        for relation, j in event['edges']:
            if relation not in ('WAW', 'WAR'):
                continue
            dep = events[j]
            distance = event['iteration']-dep['iteration']
            if event['epoch'] == dep['epoch'] and distance > 0:
                end = trace[j]['release'] or trace[j]['finish']
                reuse.append((end-trace[j]['issue'])/distance)
    gaps = [t-starts[(epoch, turn-1)] for (epoch, turn), t in starts.items()
            if (epoch, turn-1) in starts]
    return dict(launch_to_first_issue=min(starts.values())-launch,
                last_turn_to_finish=max(v['finish'] for v in trace.values())-max(starts.values()),
                pending_at_wait=waiting, intervals=gaps,
                resource_service_per_turn=max(loads.values())/len(starts),
                rollover_delay=max(reuse, default=None), turns=len(starts))


def evaluate(panels, scenarios, *, beam=32, max_proposals=4096, linked=None, profiles=None):
    """Evaluate complete physical paths before or after placement.

    Each input is a (lowering options, panel) pair. A link reader, when
    supplied, returns one (configuration count, waits) pair per physical
    operation. Emission, address verification and qualification are external.
    """
    from itertools import islice
    require(type(max_proposals) is int and 0 < beam <= max_proposals, 'search budget')
    incoming = list(islice(panels, max_proposals+1))
    feasible, rejected = [], []
    for option, plan in incoming[:max_proposals]:
        try:
            graphs = [task_graph(plan, r, linked=linked(plan, r) if linked else None)
                      for r in range(plan['cores'])]
        except ValueError as exc:
            rejected.append(dict(options=option, reason=str(exc)))
            continue
        feasible.append((option, graphs))
    if profiles is None:
        picked = nominate(feasible, scenarios, beam, max_proposals=max_proposals)
    else:
        from .rv_stream_queue import select
        require(max_proposals <= 4096, 'queue proposal limit')
        picked = select(feasible, profiles, beam)
    return dict(attempts=len(feasible)+len(rejected), rejected=rejected, selected=picked,
                truncated=len(incoming) > max_proposals, allocation_verified=False)


def reduction_window(plan, after):
    """Move only the second K weight load, retaining the two FP32 updates.

    Both X slices and both W slices must have their own intervals. The
    emitter uses a separate global descriptor for the early second W.
    """
    a, b = plan['cluster']
    k = plan['tile'][2]
    require(type(after) is int and 0 < after < a and b == 1 and
            plan['op'] == 'gemm' and plan['shape'][2] == 2*k and plan['defer']
            and plan['keep'] == 'X' and plan['cache'] == 'dequant'
            and 'waves' not in plan and 'n_pipeline' not in plan, 'split K window')
    nodes = plan['nodes']
    body = [i for i in plan['order'] if not nodes[i]['outer']]
    prefix = [i for i in plan['order'] if nodes[i]['outer']]
    require(all(nodes[i]['role'] == 'X' for i in prefix) and len(prefix) == 2*a,
            'two independent activation slices')
    kinds = [nodes[i]['kind'] for i in body]
    require(kinds == ['weight'] + ['overwrite_nt']*a + ['weight'] +
            ['accumulate_nt']*a + ['round', 'write']*a, 'split reduction order')
    first, second = body[0], body[a+1]
    for i in range(a):
        init, update = nodes[body[1+i]], nodes[body[a+2+i]]
        require(update['args'][1:] == [second, init['id']] and init['args'][1:] == [first]
                and init['rect'][:4] == update['rect'][:4] and init['rect'][4:] == [0, k]
                and update['rect'][4:] == [k, 2*k], 'incomplete reduction')
    body.insert(after+1, body.pop(a+1))
    return dict(axis='K', after=after, second=second, order=prefix+body)


def explore(op, shape, ranks, tiles, scenarios, *, groups=None, cluster_sizes=(4,),
            capacity=None, beam=32, max_proposals=4096, profiles=None):
    """Generate bounded candidates for the experimental NT and typed emitters.

    The capacity argument is an optional preallocation rejection filter.
    Successful estimates are deliberately not address or lifetime proofs.
    Re-evaluate returned options against their newly placed panels.
    """
    from itertools import product
    from .rv_stream_iterations import schedule_iterations
    from .rv_stream_panels import panel_graph, output_leases
    from .rv_stream_panel_typed import lower_panels
    from .rv_stream_waves import arrange

    require(op in ('gemm', 'bias_silu', 'w8a16') and ranks in (1, 2, 4)
            and type(ranks) is int and len(shape) == 3, 'problem domain')
    require(capacity is None or type(capacity) is int and capacity > 0, 'capacity filter')
    axes = sorted(set(groups if groups is not None else [i for i in (1, 2, 4) if i <= ranks]))
    geometry = sorted(set(tuple(t) for t in tiles))
    rejected = []

    def trial(tile, grid, a, merge, placement):
        h, w, k = tile
        args = dict(groups=grid, cluster=[a, 1], keep='X', order='row',
                    defer=True, wave=a, ahead=1, merge=merge)
        if op == 'gemm':
            cut, carry, layout = placement
            versions = 2 if cut is not None or carry is not None or layout != 'single' else 1
            bind = dict.fromkeys(('local', 'tr', 'gr'), versions-1)
            specs = dict(versions=versions, after_nt=cut)
            if carry is not None:
                specs.update(tail_window=carry)
            direct = h > 128 or w > 256
            require(k == shape[2] and (not direct or merge == 4), 'NT generator domain')
            p = panel_graph(op, shape, tile, ranks, grid, cluster=[a, 1],
                            keep='X', defer=True, direct=direct)
            require(p['loops'][1] > 1 or versions == 1, 'inactive second weight')
            arrange(p, a, 1)
            p['output_leases'] = output_leases(p, merge, merge)
            p['n_pipeline'] = schedule_iterations(p, **specs)
            p['binding'] = bind
            args.update(binding=bind, n_pipeline=specs, direct=direct, layout=2,
                        slots_out=merge, weight_layout='compact' if layout == 'single' else layout)
            floor = (2*k*(a*h+versions*w)+h*w*(4*(a+int(carry is not None))+2*merge))//64
            require(capacity is None or floor <= capacity, 'local lower bound')
        else:
            keep, timing = placement
            args.update(keep=keep, order='column' if keep == 'W' else 'row', pipeline=False)
            if op == 'w8a16':
                args['assembly'] = 'vector'
                if timing is not None:
                    args['window'] = dict(fetch_after=timing[0], prepare_before_store=timing[1])
            else:
                args['stagger'] = timing
            p, _ = lower_panels(op, 'trial', shape, tile, ranks, **args)
        return dict(tile=list(tile), options=args), p

    def generate():
        for tile, grid, a in product(geometry, axes, sorted(set(cluster_sizes))):
            require(type(a) is int and 1 < a <= 8, 'cluster size')
            if op == 'gemm':
                placements = [(None, None, 'single')]
                for layout in ('compact', 'separate_bank'):
                    placements.extend((cut, None, layout) for cut in [None, *range(1, a+1)])
                    placements.extend((cut, True, layout) for cut in (None, 1))
                joins = [a]
            elif op == 'w8a16':
                placements = [('W', None), ('X', None), ('X', (None, False))]
                placements.extend(('X', (cut, prep)) for cut in range(1, a+1)
                                  for prep in (False, True))
                joins = [1, a]
            else:
                placements = list(product(('W', 'X'), (False, True)))
                joins = [1, a]
            for merge, placement in product(joins, placements):
                try:
                    yield trial(tile, grid, a, merge, placement)
                except ValueError as exc:
                    rejected.append(dict(tile=tile, groups=grid, cluster=a, merge=merge,
                                         placement=placement, reason=str(exc)))
    result = evaluate(generate(), scenarios, beam=beam, max_proposals=max_proposals, profiles=profiles)
    result.update(invalid=rejected)
    return result
