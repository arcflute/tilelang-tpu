# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Field lifetimes and a small training-only panel cost model.

Instruction positions here refer to decoded command writes. They must not
be compared with issue ids in the panel graph. Neither is a clock.
"""
from collections import Counter
from math import log1p

from .rv_stream_plan import require


def fields(words):
    """Project the full reduction native path, retaining each field definition."""
    descriptors, counters, changes = {}, Counter(), Counter()
    issued, waits, history = 0, 0, []
    operands = {'dma_ld': 2, 'dma_st': 2, 'fmm2_nt': 3, 'cvt_f2f': 2}
    for pos, (op, *args) in enumerate(words):
        if op.startswith(('cfgtr', 'cfggr')):
            reg, value = args
            require((op.startswith('cfgtr') and 8 <= reg < 32)
                    or (op.startswith('cfggr') and 32 <= reg <= 35), 'descriptor class')
            if op in ('cfgtr', 'cfggr'):
                prior = descriptors.get(reg)
                if prior:
                    require(prior['references'], 'unread definition')
                    prior.update(next_write=pos, gap=issued-prior['last_issue']-1,
                                 waits_before_write=waits-prior['last_wait'])
                row = dict(reg=reg, generation=prior['generation']+1 if prior else 1,
                           position=pos, fields={}, references=[], next_write=None)
                history.append(row)
                descriptors[reg] = row
            require(reg in descriptors, 'field without a definition')
            current = descriptors[reg]
            require(not current['references'] and op not in current['fields'], 'late field')
            current['fields'][op] = [pos, value]
            counters[op] += 1
        elif op in operands:
            for reg in args[:operands[op]]:
                require(reg in descriptors, 'read before definition')
                event = descriptors[reg]
                shape = 'cfgtr_shape' if reg < 32 else 'cfggr_shape'
                require(shape in event['fields'], 'missing shape')
                event['references'].append(pos)
                event.update(last_issue=issued, last_wait=waits)
            issued += 1
        elif op == 'sync_i':
            waits += 1
        else:
            require(op in ('cfg_lanemask', 'cfg_satu', 'cfg_round_mode', 'cfg_quant'),
                    'unknown command family')
    previous = {}
    for e in history:
        require(e['references'], 'orphan descriptor')
        for op, (_, value) in e['fields'].items():
            key = (e['reg'], op)
            changes[op] += int(previous.get(key) != value)
            previous[key] = value
    return dict(writes=dict(counters), changed=dict(changes), history=history,
                operations=issued, waits=waits)


def fit(rows, keys, *, ridge=1.0):
    """Fit a fixed positive ridge penalty using only previously opened folds.

    Caller supplies a numerical feature dictionary per distinct physical path.
    Timing is a complete-block median. Constant features have zero weight.
    """
    import numpy as np
    require(rows and keys and ridge > 0 and all(
        r['phase'] in ('A', 'J', 'B1') and r['median'] > 0 for r in rows), 'training scope')
    ids = [r['physical'] for r in rows]
    require(len(ids) == len(set(ids)), 'duplicate physical path')
    def vector(r):
        return [log1p(r['features'][k]) for k in keys]
    x = np.asarray([vector(r) for r in rows], dtype='float64')
    y = np.log([r['median'] for r in rows])
    require(np.isfinite(x).all() and np.isfinite(y).all(), 'non-finite observations')
    scale = x.std(axis=0)
    scale[scale < 1e-10] = 1
    z = (x-x.mean(axis=0))/scale
    beta = np.linalg.solve(z.T @ z + ridge*np.eye(len(keys)), z.T @ (y-y.mean()))
    residual = np.abs(z @ beta + y.mean()-y)
    return dict(weights=dict(zip(keys, map(float, beta/scale))),
                intercept=float(y.mean()-x.mean(axis=0) @ (beta/scale)),
                training_error_log=float(np.quantile(residual, 0.9)),
                domain={k: [min(r['features'][k] for r in rows),
                            max(r['features'][k] for r in rows)] for k in keys})


def predict(model, values):
    """Out-of-domain indicator and training residual band, not a confidence interval."""
    from math import exp
    if any(values.get(k) is None for k in model['weights']):
        return None
    outside = [k for k, (lo, hi) in model['domain'].items() if not lo <= values[k] <= hi]
    x = model['intercept'] + sum(v*log1p(values[k]) for k, v in model['weights'].items())
    err = model['training_error_log']
    return dict(value=exp(x), outside=outside, band=[exp(x-err), exp(x+err)])


def rerank(model, proposals, project):
    """Apply a measured prior only on supported feature domains.

    Keep uncalibrated proposals in a separate queue ordered by the existing
    analytical score. A caller can alternate the two queues for diversity.
    """
    ranked, fallback = [], []
    for p in proposals:
        estimate = predict(model, project(p))
        if estimate is None or estimate['outside']:
            fallback.append(p)
        else:
            ranked.append((estimate, p))
    return sorted(ranked, key=lambda row: row[0]['value']), sorted(fallback, key=lambda p: p['score'])
