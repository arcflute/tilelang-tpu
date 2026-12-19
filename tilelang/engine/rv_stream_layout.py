# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Test-only layout ranking with explicit, falsifiable bank hypotheses."""
from itertools import permutations
from .rv_stream_plan import require, resources


def valid(problem, mapping):
    sizes = {b['name']: b['size'] for b in problem['buffers']}
    alignment = problem['alignment']
    cap = problem['capacity']
    require(type(alignment) is int and alignment > 0 and
            type(cap) is int and cap == problem['bank_size'] * problem['bank_count']
            and set(mapping) == set(sizes), 'native domain')
    ranges = sorted((a, a+sizes[k]) for k, a in mapping.items())
    return (all(type(a) is int and a % alignment == 0 and 0 <= a < b <= cap
                for a, b in ranges) and
            all(b <= c for (_, b), (c, _) in zip(ranges, ranges[1:])) and
            all(b <= r or a >= s for a, b in ranges for r, s in problem.get('reserved', [])))


def overlap_terms(plan):
    """Include adjacent groups and local read/write direction. Units are heuristic."""
    uses = []
    terms = {}
    for wave, group in enumerate(plan['groups']):
        for t in group:
            slots = resources(t, plan['versions'], plan['window'])
            for key in slots:
                k = t % 4
                write = 'ABC'.index(key[0]) == k
                role = k != 2
                for j, prev, w, dma in reversed(uses):
                    if wave-j > 1:
                        break
                    if key == prev:
                        continue
                    # Three classes: read/read, write/write, read/write.
                    weight = (1 if not w else 2) if w == write else 3
                    weight *= 2 if dma != role else 1
                    weight *= 2 if j == wave else 1
                    pair = tuple(sorted((prev, key)))
                    terms[pair] = terms.get(pair, 0) + weight
                uses.append((wave, key, write, role))
    return terms


def ranking(problem, plan, base, *, spaced=False):
    require(valid(problem, base), 'source placement')
    slots = sorted(base)
    sizes = {b['size'] for b in problem['buffers']}
    require(len(sizes) == 1 and len(slots) == 6, 'equal double buffers')
    size, = sizes
    terms = overlap_terms(plan)
    bank = problem['bank_size']
    offsets = tuple(sorted(base.values()))
    proposals = [offsets]
    if spaced:
        for gap in [problem['alignment'], bank//4, bank//2, bank]:
            proposals.append(tuple(i*(size+gap) for i in range(6)))
    # Integrate over the complete per-lane row including bank boundaries.
    # Adjacent banks and equal phases on four hypothetical ports are proxies.
    def histogram(start):
        return {b: min(start+size, (b+1)*bank)-max(start, b*bank)
                for b in range(start//bank, (start+size-1)//bank+1)}

    scores, cache = [], {}
    def penalty(a, b):
        if (a, b) not in cache:
            distance = abs(a-b)
            phase = (distance//problem['alignment']) % (bank//problem['alignment'])
            cache[a, b] = sum(min(x,y) * (8*(i == j) + 3*(i % 4 == j % 4)
                                + (abs(i-j) == 1) + (phase == 0))
                              for i, x in histogram(a).items()
                              for j, y in histogram(b).items())
        return cache[a, b]

    for shape in dict.fromkeys(proposals):
        for vector in permutations(shape):
            addr = dict(zip(slots, vector))
            if not valid(problem, addr):
                continue
            score = sum(weight*penalty(addr[a], addr[b]) for (a,b), weight in terms.items())
            # A larger or unaligned base can increase address materialization cost.
            cfg = sum(1+(a >= 2048)+(a % 4096 != 0) for a in vector)
            scores.append((score, cfg, max(vector)+size, vector))
    return sorted(scores)


def select(problem, plan, base, mode):
    """Only choose among recomputed candidates. The native allocator replays the result."""
    require(mode in ('best', 'holdout', 'dispersed', 'spaced', 'compact'), 'layout mode')
    if mode == 'compact':
        return base, dict(policy=mode)
    scores = ranking(problem, plan, base, spaced=mode == 'spaced')
    require(scores, 'empty placement set')
    rank = {'best': 0, 'dispersed': -1, 'holdout': len(scores)//2, 'spaced': 0}[mode]
    pick = scores[rank]
    return dict(zip(sorted(base), pick[-1])), dict(policy=mode, score=pick[0], cfg=pick[1],
        tail=pick[2], rank=rank, count=len(scores), distinct=len({s[0] for s in scores}),
        assumption='adjacent-bank and four-port proxy, no measured port map')


def reviewed_choice(place, inspect, modes=('best', 'spaced', 'compact')):
    """Try a bounded list of native assignments and return only an independently accepted one.

    The caller passes a bound native lowering and an independent consumer. A
    rejected placement has no effect on the scheduler or provider. Only expected
    per-candidate validation failures can advance to the next placement.
    """
    require(type(modes) is tuple and 0 < len(modes) <= 5
            and len(set(modes)) == len(modes)
            and all(m in ('best', 'compact', 'holdout', 'dispersed', 'spaced')
                    for m in modes), 'fallback list')
    trace = []
    for mode in modes:
        try:
            record, module = place(mode)
            require(record['execution_allowed'] is False and record['layout']['policy'] == mode
                    and valid(record['problem'], record['addresses']), 'native assignment')
            require(inspect(record, module) is True, 'independent review')
        except ValueError as exc:
            trace.append((mode, str(exc)))
            continue
        trace.append((mode, 'accepted'))
        return record, module, trace
    raise ValueError('no validated placement', trace)
