# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Paired, training-only ranking of whole schedules. Independent of target APIs."""
from math import log
from statistics import median

from .rv_stream_plan import require
from .rv_stream_feedback import rank


def paired_scores(manifest, blocks, reference):
    """Order by median log ratio plus one quarter MAD, against a common anchor."""
    rank(manifest, blocks)
    require(reference in manifest and len(blocks) >= 2, 'cohort anchor')
    samples = {k: [] for k in manifest}
    for block in blocks:
        observed = {r['label']: r['elapsed_ns'] for r in block}
        require(observed.keys() == manifest.keys(), 'incomplete block')
        for key, ns in observed.items():
            samples[key].append(log(ns / observed[reference]))
    results = []
    for label, values in samples.items():
        m = median(values)
        jitter = median(abs(z-m) for z in values)
        results.append(dict(label=label, cost=m+jitter/4, delta=m, mad=jitter,
                            win=sum(x < 0 for x in values), log_ratios=values))
    return sorted(results, key=lambda x: (x['cost'], x['label']))
