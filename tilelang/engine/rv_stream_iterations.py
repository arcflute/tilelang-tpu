# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Explicit rank-local panel iterations. This pass grants no execution rights.

The insertion coordinate counts matrix issues in the current N iteration.
At a wave boundary insert after its store drain. Otherwise insert immediately
after the indicated matrix. This parameter is independent of SSA lookahead
within a cluster. Only the raw weight producer is movable here.
"""
from .rv_stream_panels import expand
from .rv_stream_plan import require
from .rv_contracts import digest
from .rv_stream_panel_check import verify_wave, verify_output_lease


def _domain(plan):
    verify_wave(plan)
    if 'output_leases' in plan:
        verify_output_lease(plan)
    nodes = plan['nodes']
    weights = [n for n in nodes if n['kind'] == 'weight']
    copies = len(weights)
    if plan['cache'] == 'reload':
        require(1 < copies == plan['cluster'][0] == plan['waves']['size']
                and plan['op'] == 'gemm' and all(len(n['users']) == 1 for n in weights)
                and all(n['rect'] == weights[0]['rect'] for n in weights),
                'one physical weight per consumer in a single wave')
    else:
        require(copies == 1, 'one shared weight')
    require(plan['walk'] == 'row' and plan['keep'] == 'X' and plan['panel'] is None
            and plan['cluster'][1] == 1 and plan['tile'][2] == plan['shape'][2]
            and all(not n['outer'] and not n['args'] for n in weights)
            and all(n['role'] == 'X' for n in nodes if n['outer']),
            'requires one full-K weight per N iteration, with invariant X')
    require(plan['loops'][1] <= 128, 'bounded N expansion')
    return weights[0]['id']


def proposals(plan):
    """Search coordinates only. Allocation and linked paths need separate checks."""
    _domain(plan)
    yield dict(versions=1, after_nt=None)
    if plan['cache'] == 'reload':
        return
    if plan['loops'][1] > 1:
        yield dict(versions=2, after_nt=None)
        for i in range(1, plan['cluster'][0]+1):
            yield dict(versions=2, after_nt=i)


def schedule_iterations(plan, *, versions, after_nt=None, tail_window=None, after_round=None):
    """Construct one relative M epoch, including the first and last iteration."""
    weight = _domain(plan)
    require(type(versions) is int and versions in (1, 2), 'W versions')
    a = plan['cluster'][0]
    if plan['cache'] == 'reload':
        require(versions == 1 and after_nt is None, 'reload is a drained schedule')
    require(after_nt is None or
            (versions == 2 and type(after_nt) is int and 1 <= after_nt <= a),
            'prefetch requires a distinct weight slot and a matrix anchor')
    width = plan['loops'][1]
    nodes = plan['nodes']
    issues = plan.get('output_leases', {}).get('issues', plan['order'])
    body = [i for i in issues if not nodes[i]['outer']]
    matrix = [pos for pos, i in enumerate(body) if nodes[i]['engine'] == 'matrix']
    require(len(matrix) == a and body.index(weight) < matrix[0], 'weight definition')
    # Use physical store boundaries. Never split a store from its drain.
    if after_nt is not None:
        cut = matrix[after_nt-1]+1
        if after_nt < a and after_nt % plan['waves']['size'] == 0:
            cut = matrix[after_nt]
            require(nodes[body[cut-1]]['engine'] == 'store', 'incomplete wave')
    if after_round is not None:
        require(plan.get('granularity') == 1 and tail_window is None and after_nt == a
                and a == plan['output_leases']['merge'] == plan['waves']['size']
                and type(after_round) is int and 0 < after_round <= a
                and all(nodes[i]['kind'] == 'round' for i in body[cut:cut+a])
                and nodes[body[cut+a]]['kind'] == 'write',
                'late preparation requires a single protected output rectangle')
        cut += after_round
    sequence = [[0, i] for i in issues if nodes[i]['outer']]
    for j in range(width):
        for pos, i in enumerate(body):
            if i != weight or not j or after_nt is None:
                sequence.append([j, i])
            if after_nt is not None and pos+1 == cut and j+1 < width:
                sequence.append([j+1, weight])
    extra = {} if after_round is None else dict(after_round=after_round)
    if tail_window is not None:
        # Carry exactly one head accumulator across a previous epilogue.
        # In steady state a prefetched W still waits for its old slot's
        # consumer drain. The first NT can therefore precede that drain.
        require(type(tail_window) is bool and versions == 2 and width >= 2
                and plan['cache'] == 'dequant' and a > 1
                and (after_nt in (None, 1) or (not tail_window and after_nt == a))
                and plan['output_leases']['merge'] == a
                and matrix == list(range(1, a+1)), 'unsupported head carry')
        extra['tail_window'] = tail_window
        if after_nt == a:
            # A spare accumulator is still reserved. Insert a new W generation
            # after the last reader, without pulling the new NT across the drain.
            require(body[0] == weight and nodes[body[a+1]]['engine'] == 'vector'
                    and nodes[body[-1]]['engine'] == 'store', 'late load template')
            for j in range(width):
                last = sequence.index([j, body[a]])
                drain = sequence.index([j, body[-1]])
                require(last < drain, 'commit after all products')
                if j+1 < width:
                    require(sequence[last+1] == [j+1, weight]
                            and sequence[last+2] == [j, body[a+1]]
                            and sequence[drain+1] == [j+1, body[1]], 'late load boundary')
                    if j:
                        require(sequence.index([j-1, body[-1]]) < last+1,
                                'weight reuse before drain')
        if tail_window:
            require(body[0] == weight and body[-1] != weight, 'carry template')
            sequence = [[0, i] for i in issues if nodes[i]['outer']]
            for j in range(width):
                if not j:
                    sequence.extend([[j, weight], [j, body[1]]])
                if j+1 < width and after_nt == 1:
                    sequence.append([j+1, weight])
                sequence.extend([j, i] for i in body[2:a+1])
                if j+1 < width:
                    if after_nt is None:
                        sequence.append([j+1, weight])
                    sequence.append([j+1, body[1]])
                sequence.extend([j, i] for i in body[a+1:])
    return dict(axis='N', distance=int(after_nt is not None), after_nt=after_nt, **extra,
                versions=versions, weight=weight, period=versions, sequence=sequence)


def slot(plan, node, iteration, versions):
    """Local storage and subregion. The name alone never identifies a value."""
    role = node['role']
    i = node['id']
    if role == 'acc':
        h, w, _ = plan['tile']
        name = 'acc%d_%d' % (node['rect'][0]//h, node['rect'][2]//w)
        if 'tail_window' in plan.get('n_pipeline', {}) and name == 'acc0_0' and iteration % 2:
            name += '_v1'
        return name, 0
    if role == 'output':
        lease = plan.get('output_leases')
        if lease:
            offset = lease['rotation'][i]
            if lease['merge'] == 1 and lease['slots'] > 1:
                return 'out'+str(offset), 0
            return 'out', offset
        return 'out', 0
    if role == 'Y':
        return 'Y', 0
    version = iteration % versions if role == 'W' else 0
    return role+str(i)+('_v'+str(version) if version else ''), 0


def iteration_events(plan, rank, policy):
    """Expand SSA for one rank and join physical writes without dropping readers.

    Reuse edges require a later release boundary than the last logical reader.
    Publication and release are obligations on the backend, not predictions.
    """
    require(len(policy['sequence'])*plan['loops'][0] <= 65536, 'bounded event expansion')
    expected = schedule_iterations(plan, versions=policy['versions'], after_nt=policy['after_nt'],
                                   tail_window=policy.get('tail_window'),
                                   after_round=policy.get('after_round'))
    require(digest(expected) == digest(policy), 'unexpected iteration schedule')
    width = plan['loops'][1]
    events, values, latest = [], {}, {}
    leases = {b['logical'][0]: b for b in plan.get('output_leases', {}).get('bundles', [])}
    original = {(e['loop'], e['id']): e for e in expand(plan, rank)}
    remap = {}
    wait = -1
    for epoch in range(plan['loops'][0]):
        for j, idx in policy['sequence']:
            loop = epoch*width+j
            e = original[loop, idx]
            key, part = slot(plan, plan['nodes'][idx], j, policy['versions'])
            merged = leases.get(idx)
            ids = merged['logical'] if merged else [idx]
            deps = [remap[v] for i in ids for v in original[loop, i]['deps']]
            rect = list(e['rect'])
            if merged:
                rect[1] = rect[0]+merged['height']
            issue = len(events)
            loc = (key, part)
            previous = latest.get(loc) if key != 'Y' else None
            for v in deps:
                producer = events[v]
                require(latest[producer['slot'], producer['part']] == v, 'overwritten source')
                producer['consumers'].append(issue)
            rec = dict(rank=rank, epoch=epoch, iteration=j, template=idx,
                       phase=('single' if width == 1 else 'startup' if not j else
                              'drain' if j+1 == width else 'steady'),
                       kind=e['kind'], engine=e['engine'], rect=rect, dtype=e['dtype'],
                       logical=ids, inputs=deps, issue=issue, slot=key, part=part,
                       version=j % policy['versions'] if e['role']=='W' else 0,
                       generation=values.get(loc, 0), previous=previous,
                       consumers=[], wait_before=wait, drain=e['engine']=='store')
            events.append(rec)
            if key != 'Y':
                latest[loc] = issue
                values[loc] = rec['generation']+1
            for i in ids:
                remap[original[loop, i]['issue']] = issue
            if rec['drain']:
                wait = issue
    boundary = None
    for e in reversed(events):
        if e['drain']:
            boundary = e['issue']
        require(boundary is not None, 'missing drain')
        e['completion_boundary'] = boundary
    for e in events:
        readers = e['consumers']
        require(readers or e['drain'], 'unused value')
        e['last_reader'] = max(readers, default=e['issue'])
        e['release_boundary'] = events[e['last_reader']]['completion_boundary']
        if e['previous'] is not None:
            prior = events[e['previous']]
            require(prior['release_boundary'] <= e['wait_before'], 'reuse before drain')
        e['visibility_required_by'] = min(readers, default=None)
    return events


def bind_descriptors(events, epoch_template):
    """Join the emitter's definitions with SSA events across M epochs.

    A last descriptor reference marks the final issuing instruction only.
    It does not imply snapshot-at-issue, completion or release of the data.
    """
    from collections import Counter
    require(epoch_template and events and len(events) % len(epoch_template) == 0,
            'descriptor period')
    state, last, result = Counter(), {}, []
    for i, event in enumerate(events):
        entry = epoch_template[i % len(epoch_template)]
        require([event['iteration'], event['template']] == entry['point']
                and event['issue'] == i and event['epoch'] == i//len(epoch_template),
                'descriptor coordinate')
        for reg in entry['defines']:
            require(reg in entry['uses'] and type(reg) is int and 8 <= reg <= 35,
                    'descriptor definition')
            state[reg] += 1
        refs = []
        for reg in entry['uses']:
            require(state[reg] > 0, 'descriptor read before definition')
            refs.append([reg, state[reg]])
            last[reg, state[reg]] = i
        result.append(dict(event, descriptors=refs))
    for e in result:
        e['descriptor_last'] = [last[tuple(ref)] for ref in e['descriptors']]
    return result
