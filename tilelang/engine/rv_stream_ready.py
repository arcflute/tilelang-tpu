# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Incremental issue selection on two adjacent full-reduction panel instances.

Keep a fixed compute spine in each turn. The next preparation subgraph has
its own ready set, including independent producers. A plan encodes decisions
relative to the first spine. The emitter checks every turn, including exit.
"""
from collections import defaultdict
from math import prod

from .rv_contracts import digest
from .rv_stream_plan import require
from .rv_stream_queue import _amount, _project, _rank, _resource, replay


def parts(g):
    nodes = g['nodes']
    a, b = g['cluster']
    require(g.get('granularity') == 1 and g['tile'][2] == g['shape'][2]
            and g['keep'] == 'X' and g['walk'] == 'row' and b == 1
            and g['panel'] is None and g['cache'] != 'reload'
            and g['waves']['size'] == a and g['loops'][1] in range(2, 129),
            'one full resident wave and independent next preparation required')
    issues = g.get('output_leases', {}).get('issues', g['order'])
    outer = [i for i in issues if nodes[i]['outer']]
    body = [i for i in issues if not nodes[i]['outer']]
    start = next(i for i, n in enumerate(body) if nodes[n]['engine'] == 'matrix')
    prep, spine = body[:start], body[start:]
    require(all(nodes[i]['engine'] in ('load', 'view', 'vector') for i in prep)
            and len([i for i in prep if nodes[i]['kind'] == 'weight']) == 1
            and all(nodes[i]['engine'] == 'matrix' for i in spine[:a])
            and all(nodes[i]['engine'] in ('vector', 'store') for i in spine[a:])
            and (g['op'] != 'gemm' or a == 1 or g['output_leases']['merge'] == a), 'unsupported window')
    return outer, prep, spine


def interleave(g, motion):
    """Validate and expand selected actions. Never prepare a padding iteration."""
    outer, prep, spine = parts(g)
    require(type(motion) is list and len(motion) == len(prep)
            and all(type(x) is list and len(x) == 2 and type(x[0]) is int
                    and type(x[1]) is int and 0 < x[0] <= len(spine) for x in motion)
            and sorted(i for _, i in motion) == sorted(prep)
            and all(u[0] <= v[0] for u, v in zip(motion, motion[1:])), 'missing or late producer')
    groups = defaultdict(list)
    for position, node in motion:
        groups[position].append(node)
    seq = []
    emitted = set()
    nodes = g['nodes']
    def issue(j, i):
        require((j, i) not in emitted and all(
            (0 if nodes[p]['outer'] else j, p) in emitted for p in nodes[i]['args']),
            'duplicate or missing SSA version')
        emitted.add((j, i))
        seq.append([j, i])
    for i in outer+prep:
        issue(0, i)
    for j in range(g['loops'][1]):
        for offset, i in enumerate(spine, 1):
            issue(j, i)
            if j+1 < g['loops'][1]:
                for n in groups[offset]:
                    issue(j+1, n)
    return dict(schema=3, sequence=seq, motion=motion, distance=1, requires_backend_check=True)


def window(g, *, placement=None):
    """Derive legality from consumers and the verified joined-store projection.

    The last row includes an explicit native drain. Typed waits are unknown.
    For native plans the second turn has distinct W, TR and GR storage.
    """
    outer, prep, spine = parts(g)
    native = g['op'] == 'gemm'
    nodes = g['nodes']
    h, w, k = g['tile']
    a = g['cluster'][0]
    merge = g.get('output_leases', {}).get('merge', 1)
    events, action_id = [], {}
    def push(kind, edges, **kw):
        n = len(events)
        events.append(dict(index=n, kind=kind, edges=edges, **kw))
        return n
    for j in range(2):
        for i in (outer if not j else [])+prep+spine:
            node = nodes[i]
            kind = 'vector' if node['kind'] == 'broadcast' else node['engine']
            args = node['args']
            if kind == 'store' and merge > 1:
                args = next(b['sources'] for b in g['output_leases']['bundles']
                            if b['logical'][0] == i)
                require(len(args) == merge, 'incomplete rectangle')
            edges = [('value', action_id[0 if p in outer else j, p]) for p in args]
            if not j or i in spine:
                if events:
                    edges.append(('order', len(events)-1))
                if j and i == spine[0]:
                    edges.extend(('order', action_id[1, v]) for v in prep)
                    edges.append(('order', barrier))
            else:
                edges.append(('order', action_id[0, spine[0]]))
            work = h*w
            if kind == 'matrix':
                work *= k
            elif kind == 'load':
                box = node['rect']
                work = prod(y-x for x, y in zip(box[::2], box[1::2]))
                work *= 1 if node['role'] == 'W' and g['op'] == 'w8a16' else 2
            elif kind == 'store':
                work *= 2*merge
            elif i in prep:
                work = w*k if g['op'] == 'w8a16' else w
            elif node['kind'] == 'silu':
                work *= 16
            loc = placement.get((j, i), {}) if placement else {}
            ka = push(kind, edges, work=work, turn=j, template=i, role=node['role'],
                      regs=loc.get('regs', []), ranges=loc.get('ranges', []))
            action_id[j, i] = ka
            if kind == 'store':
                barrier = ka
                if native:
                    barrier = push('wait', [('value', ka)], turn=j, template=None, role='drain')
    require(len(events) <= 128, 'bounded ready frontier')
    return events, prep, spine


def estimate(tasks, prefix, profile):
    """Simulate only issued work and estimate the unfinished suffix.

    The score is a heuristic. Queue admission is distinct from operand
    publication. The prefix is replayed from reset, never from a fictitious
    free boundary at a panel transition.
    """
    head = _project(tasks, prefix)
    sim = replay([head], profile)
    spans = sim['windows'][0]
    at = spans[-1]['accept']
    floor = defaultdict(float)
    earliest = {}
    for i, span in zip(prefix, spans):
        earliest[i] = span['publish']
        r = _resource(tasks[i]['kind'], profile)
        floor[r] += max(0, span['finish']-max(at, span['start']))
    for i in sorted(tasks.keys()-set(prefix)):
        e = tasks[i]
        amount = _amount(e, profile['rates'])
        floor[_resource(e['kind'], profile)] += amount
        earliest[i] = max([at]+[earliest[p] for why, p in e['edges'] if why != 'order'])+amount
    work = max((v/profile.get('slots', {}).get(r, 1) for r, v in floor.items()), default=0)
    active = [(i, x['finish']-at) for i, x in zip(prefix, spans) if x['finish'] > at]
    return max(sim['cost'], at+work, *earliest.values()), dict(
        accept=at, active=active, critical=max(earliest.values()), resource=work,
        pending=[i for i, x in zip(prefix, spans) if x['publish'] > at],
        credits=[i for i, x in zip(prefix, spans) if x['return'] > at],
        stalls=sim['front_stalls'])


def propose(g, profiles, *, beam=12, budget=4096, placement=None):
    """Return checked lowering arguments and an audit trail of legal choices."""
    require(1 <= beam <= 32 and 1 <= budget <= 4096 and profiles, 'search bounds')
    events, prep, spine = window(g, placement=placement)
    nodes = {e['index']: e for e in events}
    deps = {i: {j for _, j in e['edges']} for i, e in nodes.items()}
    states, decisions, attempts, cut = [()], [], 0, False
    while states and len(states[0]) < len(nodes):
        rows = []
        for state in states:
            issued = set(state)
            ready = [i for i in sorted(nodes.keys()-issued) if deps[i] <= issued]
            if state and nodes[state[-1]]['kind'] == 'store' and g['op'] == 'gemm':
                ready = [i for i in ready if nodes[i]['kind'] == 'wait']
            for i in ready:
                if attempts >= budget:
                    cut = True
                    break
                seq = state+(i,)
                attempts += 1
                scores, history = zip(*(estimate(nodes, seq, p) for p in profiles))
                rows.append(dict(key=seq, costs=scores, frontier=history, ready=ready))
        ranked = _rank(rows)
        cut |= len(ranked) > beam
        states = [r['key'] for r in ranked[:beam]]
        decisions.append(ranked)
    plans = []
    for seq in states:
        count, moves = 0, []
        for i in seq:
            e = nodes[i]
            if e['turn'] == 0 and e['template'] in spine:
                count += 1
            elif e['turn'] == 1 and e['template'] in prep:
                moves.append([count, e['template']])
        spec = interleave(g, moves)
        if g['op'] == 'gemm':
            from .rv_stream_iterations import schedule_iterations
            a = g['cluster'][0]
            insert = moves[0][0]
            args = dict(versions=2, after_nt=None if insert == len(spine) else min(a, insert))
            if a < insert < len(spine):
                args.update(after_round=insert-a)
            require(schedule_iterations(g, **args)['sequence'] == spec['sequence'], 'lost cut')
        else:
            args = dict(motion=moves)
        plans.append(dict(options=args, order=seq, sequence=digest(spec['sequence'])))
    return dict(events=events, proposals=plans, attempts=attempts, decisions=decisions,
                status='BOUNDED' if cut else 'complete' if plans else 'dead end',
                execution_allowed=False)
