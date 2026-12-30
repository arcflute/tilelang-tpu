# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Opt-in proposal refinement for complete panel geometries.

The target owns both legality and allocation. A search point contains a
shape, a tile, and the resource options already used by the panel emitter.
Cost and evidence of eligibility are intentionally separate inputs.
"""
from copy import deepcopy
from math import exp, isfinite, log, log2
from statistics import median

from .rv_contracts import digest
from .rv_stream_plan import require


def _unit(x):
    require(type(x) in (float, int) and isfinite(x) and x > 0, 'positive measured quantity')
    return x


def geometry(s):
    o = s.get('options', s)
    a, b = o.get('cluster', [1, 1])
    return tuple(log2(_unit(x)) for x in (
        *s['tile'], o['groups'], a, b, o.get('merge', 1), o.get('wave', 1)))


def distance(s, other):
    """Count power-of-two changes and differences in effective policy."""
    gap = sum(abs(a-b) for a, b in zip(geometry(s), geometry(other)))
    x, y = s.get('options', s), other.get('options', other)
    for key in ('cache', 'keep', 'order', 'pipeline', 'binding', 'weight_layout',
                'epilogue_rows', 'n_pipeline', 'window'):
        gap += x.get(key) != y.get(key)
    return gap


def calibrate(samples):
    """Fit residuals to one independent training pool and retain provenance."""
    require(samples, 'empty training pool')
    residuals = []
    seen = set()
    for row in samples:
        spec = row['spec']
        key = digest(spec)
        require(key not in seen, 'duplicate training structure')
        seen.add(key)
        geometry(spec)
        err = log(_unit(row['observed']) / _unit(row['forecast']))
        residuals.append(dict(spec=deepcopy(spec), error=err, key=key))
    center = median(r['error'] for r in residuals)
    return dict(center=center, spread=median(abs(r['error']-center) for r in residuals),
                samples=sorted(residuals, key=lambda r: r['key']))


def project(spec, cost, model):
    """Return a shrunken local estimate with explicit extrapolation distance."""
    score = _unit(cost)
    if model is None:
        return dict(cost=score, weight=0., nearest=None, transferred=False)
    rows = model['samples']
    ds = [distance(spec, r['spec']) for r in rows]
    cutoff = sorted(ds)[min(len(ds), 3)-1]
    weights = [(1/(1+d), r['error']) for r, d in zip(rows, ds) if d <= cutoff]
    local = sum(k*v for k, v in weights) / sum(k for k, _ in weights)
    share = 1/(1+min(ds)/4)
    shift = model['center'] + share * (local-model['center'])
    return dict(cost=score*exp(shift), weight=share, nearest=min(ds),
                transferred=True, local=local, log_adjustment=shift)


def nominate(candidates, parent, model, *, limit):
    """Cycle between close variants, resource changes and novel structures.

    Candidate filtering must precede this step. Selection is deterministic for
    the same set. A later physical duplicate or failed lowering uses the next
    eligible representative, never an additional run of the same artifact.
    """
    require(type(limit) is int and 0 <= limit <= 96, 'proposal budget')
    pending = {}
    for row in candidates:
        s = row['spec']
        key = digest(s)
        if distance(s, parent) == 0:
            continue
        require(key not in pending or row['cost'] == pending[key]['prior'], 'inconsistent costs')
        pending[key] = dict(spec=s, prior=row['cost'], **project(s, row['cost'], model))
    out = []
    anchors = [parent]
    while pending and len(out) < limit:
        channel = len(out) % 3
        def choice(key):
            item = pending[key]
            s, score = item['spec'], item['cost']
            if channel == 0:
                return (distance(parent, s), score, key)
            if channel == 1:
                # A matrix or reuse change is worth a separate attempt even
                # when it does not inherit the original height.
                return (geometry(parent) == geometry(s), score, key)
            return (-min(distance(s, x) for x in anchors), score, key)
        k = min(pending, key=choice)
        row = pending.pop(k)
        out.append(dict(row, key=k, intent=('neighbor', 'alternative', 'coverage')[channel]))
        anchors.append(row['spec'])
    return out


def transfer(parent, shape, ranks, tiles):
    """Generate exact-divisor re-partitions, preferring unchanged code geometry."""
    require(len(shape) == 3 and all(type(x) is int and x > 0 for x in shape)
            and type(ranks) is int and ranks > 0, 'problem dimensions')
    m, n, k = shape
    ordered = {}
    for tile in tiles:
        require(len(tile) == 3 and all(type(x) is int and x > 0 for x in tile), 'tile')
        for g in range(1, ranks+1):
            if ranks % g:
                continue
            s = deepcopy(parent)
            s.update(tile=list(tile), shape=list(shape))
            o = s.get('options', s)
            o['groups'] = g
            a, b = o.get('cluster', [1, 1])
            h, w, step = tile
            if m % (g*a*h) or n % ((ranks//g)*b*w) or k % step:
                continue
            key = (list(tile) != parent['tile'], distance(s, parent), digest(s))
            ordered[key] = s
    return [ordered[key] for key in sorted(ordered)]
