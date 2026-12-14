# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""A single extra experimental assignment for a frozen set of value roles."""
from collections import Counter
from copy import deepcopy
from itertools import combinations, islice, product
from math import prod

from .rv_address_feedback import _contacts
from .rv_contracts import digest
from .rv_dependency_trace import PAGE
from .rv_role_layout_check import VERSION


def propose(shadow, options):
    """Charge whole vectors, including collisions. Never mutate a partial IR."""
    problem = shadow['native_problem']
    limits = shadow['allocation_limits']
    x = shadow['actual_addresses']
    aligned, bank = problem['alignment'], problem['bank_size']
    sizes = [b['size'] for b in problem['buffers']]
    end = min(problem['capacity'], options['max_end'] or problem['capacity'])
    groups, adds = _contacts(shadow)
    separated = {(i,j) for triple in adds for i,j in combinations(triple,2)
                 if x[i]//bank != x[j]//bank}
    pins = {}
    for _, i, addr in options['equalities']:
        if pins.setdefault(i,addr) != addr:
            raise ValueError('inconsistent value addresses for one owner')
    points = [([pins[i]] if i in pins else range(0,end-size+1,aligned))
              for i,size in enumerate(sizes)]
    volume = prod(map(len,points))
    if len(points)-len(pins)>2:
        raise ValueError('outside limited free-owner search')
    rejected = Counter()
    records = []
    best = None
    for v in islice(product(*points),options['attempts']):
        spans = sorted((a,a+n) for a,n in zip(v,sizes))
        if any(lo<0 or lo%aligned or hi>end for lo,hi in spans):
            fee = 'bounds'
        elif any(lo<b and a<hi for lo,hi in spans for a,b in limits['reserved']):
            fee = 'reserved'
        elif any(a[1]>b[0] for a,b in zip(spans,spans[1:])):
            fee = 'overlap'
        elif any(v[i]//bank==v[j]//bank for i,j in separated):
            fee = 'extra_intra_add'
        else:
            def shared(unit):
                return sum(any(v[d]//unit==v[t]//unit for t in operands)
                           for d,operands in groups)
            inner = sum(v[i]//bank==v[j]//bank for operands in adds
                        for i,j in combinations(operands,2))
            fee = [shared(PAGE), shared(bank), inner, sum(sizes), spans[-1][1],
                   sum(a!=b for a,b in zip(x,v))]
            if best is None or (fee,v)<best[:2]:
                best = fee,v,len(records)
        if isinstance(fee,str):
            rejected[fee] += 1
        records.append([list(v),fee])
    return dict(request=digest(options), domain=volume, attempts=len(records), records=records,
                limited=len(records)<volume, rejected=dict(rejected),
                winner=None if best is None else best[2],
                finalists=[] if best is None or not options['replays'] else [list(best[1])])


def compare(view, base, original, cfg, comparison, attempt, emit):
    """The prior winner is immutable. The anchor has its own comparison root."""
    from . import rv_role_layout_check as audit
    from .rv_execution_layout import choose
    from .rv_mixed_prefix import describe
    req = cfg['role_study']
    charged = comparison['study']['attempts']
    replayed = len(comparison['trials'])
    roles = view['roles'][:2 if req['roles']=='inputs' else 3]
    eq = [[r['source'], r['selected']['owner'], r['serial']['address']] for r in roles]
    options = dict(version=VERSION, reference=digest(view), plan=base['plan_digest'],
                   baseline=digest(base), equalities=eq, max_end=cfg['execution_study']['max_end'],
                   attempts=min(req['attempts'],4096-charged), replays=min(req['replays'],4-replayed))
    study = propose(base['shadow'],options)
    out = dict(options=options, study=study, execution_allowed=False, real='retain_native',
               proposals=charged+study['attempts'], replays=replayed+len(study['finalists']),
               status=audit.disposition(study,options))
    if not study['finalists']:
        return out
    trial = attempt((study,options,0))
    if trial['status']!='OBSERVED' or trial.get('conditional_check')!='MATCHED':
        raise ValueError('role replay failed verification')
    # The independent M40 consumer uses the one actually materialized constrained
    # candidate as its reference. Marginal cost vs the native base is in study.
    choice = choose(deepcopy(trial),dict(trials=[]),deepcopy(cfg['execution_study']))
    s = trial['shadow']
    export = dict(request=digest(cfg['execution_study']),decision=digest(choice),
                  roots=digest([view,options,study]),selected=choice['selected'],
                  plan=trial['plan_digest'],entity=digest(trial),positions=s['actual_addresses'],
                  allocated_ir=s['schedule_after_address'],protected_text=s['schedule_source'],
                  execution_allowed=False)
    prefix = describe(deepcopy(trial),deepcopy(export))
    out.update(trial=trial,choice=choice,export=export,prefix=prefix)
    if 'order_study' in cfg:
        out['control'] = 'NOT_REQUESTED'
    else:
        from .rv_snapshot_scope import plan
        overlay = plan(deepcopy(trial),deepcopy(choice),deepcopy(cfg['snapshot_study']),_paired=True)
        out['snapshot'] = overlay
    edges = choice['chosen']['edges']
    if edges is None or original['chosen']['edges'] is None:
        out['comparison'] = 'UNKNOWN'
    elif set(map(tuple,edges)) == set(map(tuple,original['chosen']['edges'])):
        out['comparison'] = 'equal_edges'
    else:
        out['comparison'] = 'different_edges'
    if 'snapshot' in out and overlay['status']=='CONDITIONAL' and out['comparison']=='equal_edges':
        out['native'] = emit(*deepcopy((trial,export,prefix,overlay)))
    return deepcopy(out)
