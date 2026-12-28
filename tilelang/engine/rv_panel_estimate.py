# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Test-only panel cost features. No timing decision can change a proof."""
from collections import Counter
from fractions import Fraction
from math import dist, isfinite, log1p

from .rv_stream_panel_check import verify_wave
from .rv_stream_panel_cost import accesses
from .rv_stream_plan import require


def project(graph, rank):
    """Collapse a rectangular output group to a single consuming event."""
    verify_wave(graph)
    if 'n_pipeline' in graph:
        # The inter-iteration graph has already joined the source subregions.
        yield from accesses(graph, rank)
        return
    bundles = graph.get('output_leases', {}).get('bundles', [])
    sizes = {i: len(b['logical']) for b in bundles for i in b['logical']}
    last = {b['logical'][-1] for b in bundles}
    tickets = []
    for n in accesses(graph, rank):
        if n['engine'] != 'store' or n['id'] not in sizes:
            yield n
            continue
        tickets.append(n)
        if n['id'] in last:
            require(len(tickets) == sizes[n['id']] and
                    all(p['loop'] == n['loop'] for p in tickets), 'cross-iteration store')
            yield dict(n, base=tickets[0]['base'], rows=sum(p['rows'] for p in tickets),
                       work=sum(p['work'] for p in tickets),
                       deps=[d for p in tickets for d in p['deps']])
            tickets.clear()
    require(not tickets, 'unterminated output')


def envelope(graph, counters, rates, *, shared=False, drain=False):
    """A single-issue estimate under caller-supplied service assumptions.

    Private ports produce an independent completion bound. A common bus
    produces a second capacity bound. Neither models actual bus arbitration.
    """
    keys = ('fixed', 'field', 'issue', 'switch', 'launch', 'byte', 'nt', 'vector', 'sync')
    require(all(type(rates[k]) in (int, Fraction) and rates[k] >= 0 for k in keys)
            and len(counters) == graph['cores'], 'rate or rank mismatch')
    paths = []
    aggregate = Counter()
    for r, observed in enumerate(counters):
        events = list(project(graph, r))
        counts = Counter(e['engine'] for e in events)
        require(observed['nt'] == counts['matrix'] and observed['store'] == counts['store']
                and observed['bytes'] == sum(e['work'] for e in events
                                             if e['engine'] in ('load', 'store')),
                'decoded workload drift')
        pressure = observed['writes'] - sum(counts[k] for k in ('matrix', 'load', 'store'))
        require(pressure >= 0, 'incomplete command path')
        # Non-DMA, non-matrix writes include configuration and vector macros.
        launch = Fraction(pressure*rates['field'], len(events))
        clock = 0
        port = Counter()
        published = {}
        stalls = 0
        direction = ''
        for n in events:
            unit = n['engine']
            clock += rates['issue'] + launch
            if unit in ('load', 'store'):
                if direction and direction != unit:
                    clock += rates['switch']
                direction = unit
                duration = rates['launch'] + n['work']*rates['byte']
                if shared:
                    unit = 'dma'
            else:
                duration = n['work']*rates['nt' if unit == 'matrix' else 'vector']
            ready = max((published[p] for p in n['deps']), default=0)
            stalls += max(0, ready-max(clock, port[unit]))
            published[n['issue']] = port[unit] = max(clock, ready, port[unit]) + duration
            aggregate[unit] += duration
            if drain and n['engine'] == 'store':
                clock = max(port.values()) + rates['sync']
        paths.append(dict(finish=max(clock, *port.values()), starvation=stalls,
                          services=dict(counts), writes=observed['writes']))
    limit = aggregate['dma'] if shared else 0
    times = [p['finish'] for p in paths]
    return dict(cost=rates['fixed']+max(max(times), limit)+rates['sync'],
                paths=paths, imbalance=max(times)-min(times), capacity=limit)


def features(rows, variant):
    """Summarize physical rank paths with an optional richer trace profile."""
    require(rows and all(type(row.get(k)) is int and row[k] >= 0
                         for row in rows for k in ('writes', 'bytes')), 'rank counters')

    def peak(key):
        return max(row.get(key, 0) for row in rows)

    core = [len(rows), peak('writes'), peak('bytes')]
    require(variant in ('count', 'coarse', 'bottleneck'), 'model family')
    if variant == 'count':
        return core[1:2]
    if variant == 'coarse':
        return core
    volume = sum(row['bytes'] for row in rows)
    return core + [volume, peak('bytes')-min(row['bytes'] for row in rows),
                   max(peak('bytes'), volume//2)] + [
        peak(k) for k in ('config', 'load', 'store', 'nt', 'vec', 'switch', 'fence',
                          'dq', 'peak_live', 'critical', 'stall', 'reload')]


def calibrated(training, query, variant):
    """Estimate host segments and total separately from disjoint observed paths.

    Training consists of (decoded path digest, counters, segment medians).
    Ratios and sample ranks never serve as features. Estimate each segment
    on log-transformed counts with the same inverse-distance kernel.
    """
    fingerprint, rows = query
    require(training and len(set(t[0] for t in training)) == len(training)
            and all(t[0] != fingerprint for t in training), 'duplicate or leaked path')
    x = [log1p(a) for a in features(rows, variant)]
    values = []
    for _, data, medians in training:
        require(len(medians) == 3 and all(isfinite(v) and v > 0 for v in medians),
                'latency units')
        delta = dist(x, [log1p(a) for a in features(data, variant)])
        values.append((1 / (0.05 + delta**2), medians))
    total = sum(w for w, _ in values)
    return tuple(sum(w*t[j] for w, t in values)/total for j in range(3))
