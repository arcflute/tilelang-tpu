# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Time-window hypotheses for opt-in RV search. No decisions about safety."""
from itertools import permutations
from .rv_stream_plan import require, resources
from .rv_stream_layout import valid


def intersection(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def pressure(accesses):
    """Integrate simultaneous traffic, retaining exact local intervals."""
    terms = {}
    for j, (span, loc, write, dma) in enumerate(accesses):
        for other, key, store, engine in accesses[:j]:
            duration = intersection(span, other)
            if duration and loc[0] != key[0]:
                weight = (3 if write != store else 2 if write else 1)
                pair = tuple(sorted((loc, key)))
                terms[pair] = terms.get(pair, 0) + duration * weight * (1 + (engine != dma))
    return terms


def estimate(events, plan, width, rates, *, unified=False):
    """Relative weights, not cycles. Publication and release conservatively coincide.

    Score a prefix. Data dependencies are independent of queue order. Same engine
    FCFS and shared vs separate read/write engines are alternative scenarios.
    """
    require(len(rates) == 5 and all(type(x) is int and 0 < x <= 4096 for x in rates), 'rates')
    rd, alu, wr, issue, turn = rates
    pipe, busy, access, times, programmed = {}, {}, [], [], set()
    direction, changes, cursor, configurations = None, 0, 0, 0
    granule = width//4
    for task, col, length in events:
        k = task % 4
        dma = k != 2
        store = k == 3
        roles = resources(task, plan['versions'], plan['window'])
        descriptors = {(dma, s, col, length) for s in roles}
        fields = 2*len(descriptors - programmed) + int(dma)
        programmed.update(descriptors)
        configurations += fields
        cursor += issue + (fields*issue+3)//4
        slots = [(s, b) for s in roles for b in range(col, col+length, granule)]
        engine = ('both' if unified else 'W' if store else 'R') if dma else 'C'
        start = max(cursor, pipe.get(engine, 0), *(busy.get(t, 0) for t in slots))
        if dma and direction is not None and store != direction:
            start += turn
            changes += 1
        if dma:
            direction = store
        end = start + max(1, ((wr if store else rd) if dma else alu)*length//width)
        pipe[engine] = end
        busy.update(dict.fromkeys(slots, end))
        for s in roles:
            writes = 'ABC'.index(s[0]) == k
            span = ((start, end) if dma else
                    (start+(end-start)//3, end) if writes else
                    (start, end-(end-start)//3))
            access.append((span, (s, 2*col, 2*length), writes, dma))
        times.append(dict(issue=cursor, start=start, publish=end, release=end, visible=end,
                          fields=fields, engine=engine))
    return dict(windows=times, activity=access, makespan=max(pipe.values(), default=0),
                switches=changes, cfg=configurations, drain=max(pipe.values(), default=0)-cursor)


def costs(problem, terms, candidates):
    """Entire per-lane ranges, bank groups, relative phase. Port mapping unknown."""
    bank = problem['bank_size']
    cache = {}
    def conflict(i, n, j, m):
        k = (i,n,j,m)
        if k not in cache:
            def segments(a, size):
                for b in range(a//bank, (a+size-1)//bank+1):
                    yield b, min((b+1)*bank, a+size)-max(a, b*bank)
            cache[k] = sum(min(u, v)*(8*(a == b)+3*(a%4 == b%4)
                                     +(abs(a-b) == 1)+((i-j)%bank == 0))
                           for a,u in segments(i,n) for b,v in segments(j,m))
        return cache[k]
    for addr in candidates:
        yield sum(weight*conflict(addr[a]+i, n, addr[b]+j, m)
                  for ((a,i,n),(b,j,m)),weight in terms.items())


def rankings(problem, events, plan, width, rates, base):
    require(valid(problem, base) and len(base) <= 6, 'window placement domain')
    names = sorted(base)
    layouts = [dict(zip(names, v)) for v in permutations(sorted(base.values()))]
    layouts = [m for m in layouts if valid(problem, m)]
    scenarios = [estimate(events, plan, width, rates, unified=u) for u in (False,True)]
    separate, shared = [list(costs(problem, pressure(s['activity']), layouts)) for s in scenarios]
    ranking = sorted((a+b, a, b, tuple(m[k] for k in names)) for a,b,m in zip(separate,shared,layouts))
    return ranking, scenarios
