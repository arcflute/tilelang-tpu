# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Bounded list scheduling of independent, no-alias binary tiles for RV studies.

Only the explicit experiment exporter consumes this module. A wave is a set
of independent operations. Its logical capacity does not imply queue capacity.
"""
from itertools import product


def require(ok, message):
    if not ok:
        raise ValueError(message)


def resources(task, versions, window):
    tile, kind = divmod(task, 4)
    roles = ('A', 'B', 'ABC', 'C')[kind]
    return [r + str(tile % window % versions['ABC'.index(r)]) for r in roles]


def _waves(length, versions, depth, priority):
    # Ready tasks depend on producers and on the last reader of a recycled slot.
    parents = {}
    for t in range(length):
        for k in range(4):
            key = 4*t+k
            deps = {4*t+x for x in ((), (), (0, 1), (2,))[k]}
            if k < 3 and t >= versions[k]:
                deps.add(4*(t-versions[k]) + (2 if k < 2 else 3))
            if k < 2 and t >= depth:
                deps.add(4*(t-depth)+2)
            parents[key] = deps
    next_ = [0]*4
    done, result = set(), []
    while len(done) < len(parents):
        wave = []
        for role in priority:
            k = 'ABCW'.index(role)
            task = 4*next_[k]+k
            if task in parents and parents[task] <= done:
                next_[k] += 1
                wave.append(task)
        require(wave, 'unsatisfied dependence')
        result.append(wave)
        done.update(wave)
    return result


def schedule(count, window, expanded, priority='WCAB', versions=None, depth=None):
    """Score finite periodic schedules. Try all supported buffer multiplicities."""
    require(type(count) is int and type(window) is int and 1 <= window <= count <= 256,
            'finite window')
    require(type(expanded) is bool and sorted(priority) == sorted('ABCW'), 'policy')
    if versions is not None:
        require(len(versions) == 3 and all(type(n) is int and 1 <= n <= 3 for n in versions),
                'buffer versions')
    require(depth is None or (type(depth) is int and 1 <= depth <= 3), 'prefetch distance')
    table = []
    domain = product(range(1, 4), repeat=3) if expanded else [(2, 1, 1)]
    for vs in domain:
        if versions is not None and tuple(versions) != vs:
            continue
        for distance in range(1, 4):
            if depth is not None and depth != distance:
                continue
            seq = _waves(window, vs, distance, priority)
            # Prefer balanced waves, then fewer slots and less read-ahead.
            cost = [len(seq), sum((4-len(g))**2 for g in seq), sum(vs), distance]
            table.append((cost, vs, distance, seq))
    require(table, 'no supported plan')
    _, best, distance, template = min(table)
    groups = []
    for i in range(0, count, window):
        tail = min(count-i, window)
        for wave in template if tail == window else _waves(tail, best, distance, priority):
            groups.append([t+4*i for t in wave])
    return dict(groups=groups, versions=list(best), depth=distance, priority=priority,
                window=window, count=count, proposals=[[list(v), d, cost] for cost,v,d,_ in table])


def place(problem, groups, versions, window, colour):
    """Minimize simultaneous bank conflicts over a bounded family of layouts."""
    bank, size = problem['bank_size'], problem['capacity']
    buffers = {b['name']: b['size'] for b in problem['buffers']}
    require(size == bank * problem['bank_count'] and sum(buffers.values()) <= size,
            'native geometry')
    slots = sorted(buffers)
    accesses = [[s for x in wave for s in resources(x, versions, window)] for wave in groups]
    proposals = []
    banks = (max(buffers.values())+bank-1)//bank
    for stride in range(banks, problem['bank_count']):
        addr = {s: (i * stride % problem['bank_count']) * bank for i,s in enumerate(slots)}
        ordered = sorted(addr.values())
        if ordered[-1]+banks*bank > size or any(y-x < banks*bank
                                                for x,y in zip(ordered,ordered[1:])):
            continue
        cost = sum(len(wave) - len({addr[s]//bank for s in wave}) for wave in accesses)
        proposals.append((cost, max(addr.values()), stride, addr))
    require(proposals and type(colour) is int and colour >= 0, 'bank search')
    return sorted(proposals)[colour % len(proposals)][3]


def verify(plan):
    """Independently consume versions, including the wrap and drain of each period."""
    n, win, vs = (plan[k] for k in ('count', 'window', 'versions'))
    require(type(win) is type(n) is int and 1 <= win <= n <= 256, 'extent')
    require(len(vs) == 3 and all(type(x) is int and 1 <= x <= 3 for x in vs), 'slot counts')
    seen, live, last, edges = set(), {}, {}, []
    peak, previous = 0, 0
    for j, group in enumerate(plan['groups']):
        require(0 < len(group) <= 4 and all(type(t) is int and 0 <= t < 4*n for t in group),
                'group bounds')
        require(len({t%4 for t in group}) == len(group), 'role reuse')
        require(len({t//4//win for t in group}) == 1, 'window crossing')
        current = group[0]//4//win
        require(previous == current or (not live and current == previous+1), 'undrained window')
        previous = current
        occupied = set()
        for t in group:
            i, k = divmod(t, 4)
            require(t not in seen, 'duplicate issue')
            seen.add(t)
            for r in ((0,), (1,), (0,1,2), (2,))[k]:
                slot = 'ABC'[r]+str((i % win) % vs[r])
                require(slot not in occupied, 'within-wave alias')
                occupied.add(slot)
                if slot in last:
                    prev, prior = last[slot]
                    require(prior < j, 'no read in producer wave')
                    edges.append([prev,t,'WAR' if r == k else 'RAW',slot])
                if r == k:
                    require(slot not in live, 'early reuse')
                    live[slot] = i
                else:
                    require(live.pop(slot, None) == i, 'wrong value generation')
                last[slot] = (t,j)
        peak = max(peak, len(live))
    require(not live and len(seen) == 4*n, 'incomplete drain')
    return edges, peak


def offsets(rows, cols, width):
    """Exact affine coverage, checked by a partition of every row."""
    require(all(type(x) is int and x > 0 for x in (rows,cols,width)) and
            rows*cols == 2**22 and rows%64 == cols%width == width%64 == 0 and
            width <= 16384 and cols <= 16384, 'unsupported geometry')
    spans = []
    for r in range(0, rows, 64):
        for c in range(0, cols, width):
            spans.append(2*(r*cols+c))
            require(c+width <= cols and r+64 <= rows, 'right or bottom edge')
    require(len(spans)*64*width == rows*cols and
            spans[-1]+2*(63*cols+width) == 2*rows*cols, 'coverage')
    return spans


def barriers(plan, policy):
    """Return wave indices followed by explicit waits for a validated plan."""
    require(policy in ('wave', 'window', 'local', 'exit'), 'synchronization policy')
    groups, window = plan['groups'], plan['window']
    if policy == 'exit':
        return set()
    if policy == 'wave':
        return set(range(len(groups)))
    fences = {len(groups)-1}
    if policy == 'window':
        return fences | {j for j, (a,b) in enumerate(zip(groups, groups[1:]))
                         if a[0]//4//window != b[0]//4//window}

    written = set()
    for j, wave in enumerate(groups):
        # A fence before a wave protects the whole wave. Accumulating slots
        # one task at a time could discard a write earlier in that same wave.
        outputs = {resources(t, plan['versions'], window)[-1] for t in wave if t%4 != 3}
        if written & outputs:
            fences.add(j-1)
            written.clear()
        written.update(outputs)
    return fences
