# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Training-only structural proposal scores. No device APIs or dispatch decisions."""
from math import isfinite, sqrt
from statistics import mean

from .rv_stream_plan import require
from .rv_stream_windows import estimate, pressure, costs


def features(plan, width, problem, addresses, events, rates):
    """No identifiers, placement scores, measurement order or run timestamps."""
    attrs = []
    for combined in (True, False):
        estimate_ = estimate(events,plan,width,rates,unified=combined)
        overlap = pressure(estimate_['activity'])
        traffic, = costs(problem,overlap,[addresses])
        attrs.extend([estimate_['makespan'], traffic/width])
    fields = estimate_['cfg']
    counts = [sum(t%4==k for t,_,_ in events) for k in range(4)]
    serial_tail = estimate_['drain']
    return [*counts, fields, estimate_['switches'], serial_tail, *attrs]


def fit(X, y, shrink=4):
    """Small, centered ridge fit by coordinate descent on scaled columns."""
    require(len(X)==len(y) and len(X)>1 and len(X[0]) and shrink>0 and
            all(len(x)==len(X[0]) for x in X) and
            all(isfinite(v) for row in [*X,y] for v in row), 'invalid training data')
    center = list(map(mean,zip(*X)))
    scale = [sqrt(mean([(v-c)**2 for v in col])) or 1.0 for c,col in zip(center,zip(*X))]
    matrix = [[(v-c)/s for v in values] for c,s,values in zip(center,scale,zip(*X))]
    coef = [0.0]*len(scale)
    residual = [z-mean(y) for z in y]
    for _ in range(128):
        delta = 0.0
        for j, col in enumerate(matrix):
            step = (sum(a*b for a,b in zip(col,residual))-shrink*coef[j]) / (
                shrink + sum(a*a for a in col))
            coef[j] += step
            delta = max(delta,abs(step))
            for i,a in enumerate(col):
                residual[i] -= a*step
        if delta < 1e-11:
            break
    return dict(mean=mean(y),center=center,scale=scale,weights=coef,shrink=shrink)


def predict(model, x):
    return model['mean']+sum(w*(v-c)/s for w,v,c,s in zip(
        model['weights'],x,model['center'],model['scale'],strict=True))


def evaluate(scores, measured):
    """Spearman with tied ranks, top-two recall and loss at the predicted minimum."""
    require(len(scores)==len(measured)>=2 and all(map(isfinite,[*scores,*measured])),
            'evaluation cohort')
    def ranks(values):
        return [sum(y<x for y in values)+(values.count(x)-1)/2 for x in values]
    a,b = ranks(scores),ranks(measured)
    z = (len(a)-1)/2
    scale = sqrt(sum((x-z)**2 for x in a)*sum((x-z)**2 for x in b))
    picked = [i for i,x in enumerate(a) if x==min(a)]
    return dict(spearman=sum((x-z)*(y-z) for x,y in zip(a,b))/scale if scale else None,
                recall=sum(x<2 and y<2 for x,y in zip(a,b))/2,
                regret=mean(measured[i] for i in picked)-min(measured))
