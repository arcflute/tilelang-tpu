# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Experimental issue order search. No target or dispatch registration."""
from functools import lru_cache
from itertools import permutations, product

from .rv_stream_plan import schedule, resources, require, verify


def frontier(state, count, versions=(2, 2, 2)):
    """Monotone issue cursors. Completion is a separate constraint."""
    a, b, c, w = state
    bounds = c + versions[0], c + versions[1], min(a, b, w+versions[2]), c
    for k, cursor in enumerate(state):
        if cursor < min(count, bounds[k]):
            nxt = list(state)
            nxt[k] += 1
            yield cursor*4+k, tuple(nxt)


def order_count(count):
    require(type(count) is int and 0 < count <= 32, 'count')

    @lru_cache(None)
    def visit(state):
        if min(state) == count:
            return 1
        return sum(visit(q) for _, q in frontier(state, count))

    return visit((0, 0, 0, 0))


def all_four():
    def walk(prefix, state):
        if len(prefix) == 16:
            yield prefix
        for task, q in frontier(state, 4):
            yield from walk(prefix+(task,), q)
    yield from walk((), (0, 0, 0, 0))


def independent_orders():
    """Enumerate orders with frozen membership, including both draining waves."""
    template = schedule(4, 4, True)['groups']
    yield from product(*(permutations(g) for g in template))


def legacy_orders():
    for versions in product(range(1, 4), repeat=3):
        for depth in range(1, 4):
            for order in permutations('ABCW'):
                p = schedule(4, 4, True, ''.join(order), versions, depth)
                yield tuple(sum(p['groups'], []))


def _pack(order, versions, window):
    groups, busy, kinds = [], set(), set()
    for task in order:
        slots = set(resources(task, versions, window))
        if not groups or task % 4 in kinds or busy & slots:
            groups.append([])
            busy.clear()
            kinds.clear()
        groups[-1].append(task)
        busy.update(slots)
        kinds.add(task % 4)
    return groups


def timeline(groups, versions, window, weights=(5, 5, 3, 5)):
    """Rank hypotheses, never materialize a wait from an estimated cycle.

    Release follows the last source read. Publication follows the producer.
    The abstract clocks conservatively charge a separate acceptance per issue
    and a change of direction. The pending list tracks committed destinations.
    """
    visible, released, pending, events = {}, {}, [], []
    engines = [0, 0]
    cursor = turns = peak = 0
    direction = None
    for wave in groups:
        for task in wave:
            k = task % 4
            engine = int(k == 2)
            slots = resources(task, versions, window)
            src = slots if k == 3 else slots[:-1]
            dst = slots[-1:] if k != 3 else []
            change = not engine and direction is not None and direction != (k == 3)
            if not engine:
                direction = k == 3
            turns += int(change)
            cursor += 1 + int(not engine)
            pending = [item for item in pending if item[0] > cursor]
            dependencies = [visible[r] for r in src] + [released.get(r, 0) for r in dst]
            first = max([cursor, engines[engine]] + dependencies) + int(change)
            end = first + weights[k]
            engines[engine] = end
            for r in src:
                released[r] = end
            for r in dst:
                visible[r] = end
            pending.append((end, task))
            peak = max(peak, len(pending))
            events.append((task, cursor, first, end, len(pending)))
    return max(engines), turns, peak, events


def beam(count, versions=(2, 2, 2), limit=64, weights=(5, 5, 3, 5)):
    """Bounded ready-event search. Retain several paths at identical cursors."""
    require(type(count) is int and 1 <= count <= 32 and type(limit) is int and
            1 <= limit <= 512, 'search cap')
    active = [((0, 0, 0, 0), ())]
    dropped = visited = 0
    for _ in range(4*count):
        best = {}
        for state, path in active:
            for task, nxt in frontier(state, count, versions):
                visited += 1
                order = path+(task,)
                waves = _pack(order, versions, count)
                tail, turns, peak, events = timeline(waves, versions, count, weights)
                cost = tail + 2*turns + len(waves) + peak - 2*nxt[2] - nxt[3]
                signature = nxt, tuple(t % 4 for t in order[-2:])
                vector = cost, tail, peak, turns, len(waves), order
                if signature not in best or best[signature] > vector:
                    best[signature] = vector
        ordered = sorted((v, s) for (s, _), v in best.items())
        dropped += max(0, len(ordered)-limit)
        active = [(s, vec[-1]) for vec, s in ordered[:limit]]
    return [p for _, p in active], dict(visited=visited, cut=dropped,
                                        status='BOUNDED', width=limit)


def choose(plan, policy, index=0, weights=(5, 5, 3, 5)):
    """Apply one reproducible policy to a real stream plan before address replay."""
    n, w, versions = plan['count'], plan['window'], plan['versions']
    require(type(index) is int and index >= 0 and n == w, 'single window')
    if policy == 'serial':
        groups = [[i] for i in range(4*n)]
        meta = dict(status='reference')
    elif policy == 'phases':
        require(n >= 4 and versions == [2]*3, 'steady-state pair')
        # Choose prologue, odd/even steady state and epilogue independently.
        domain = [list(permutations(wave)) for wave in plan['groups']]
        phases = [0, 1] + [2+i%2 for i in range(n-2)] + [4, 5]
        require(len(domain) == len(phases), 'wave topology')
        rank, digits = index, {}
        groups = []
        for phase, options in zip(phases, domain):
            if phase not in digits:
                rank, digits[phase] = divmod(rank, len(options))
            groups.append(list(options[digits[phase]]))
        require(rank == 0, 'permutation rank')
        meta = dict(status='independent', digits=list(digits.values()))
    elif policy == 'ready':
        candidates, meta = beam(n, tuple(versions), weights=weights)
        require(index < len(candidates), 'frontier rank')
        groups = _pack(candidates[index], versions, n)
        meta['finalists'] = len(candidates)
    else:
        raise ValueError('experimental policy')
    tail, turns, peak, events = timeline(groups, versions, w, weights)
    policy_record = dict(version=2, policy=policy, index=index, weights=list(weights),
                         cost=tail, turns=turns, peak=peak, estimate=events, search=meta)
    result = dict(plan, groups=groups, experiment=policy_record)
    verify(result)
    return result
