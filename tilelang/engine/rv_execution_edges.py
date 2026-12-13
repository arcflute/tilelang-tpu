# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Counterfactual command dependencies. No control calls and no real admission."""
from .rv_contracts import digest
from .rv_counter_period import u32
from .rv_dependency_trace import recover_target, MOD
from .rv_issue_samples import MODES
from .rv_mixed_completion import gated

CONDITIONS = ('same_subject_and_period', 'ordered_unit_publications', 'accepted_intact',
              'no_external_producers', 'normal_enabled_data_commands', 'full_prefix_drain',
              'own_reference_at_group_entry', 'publication_models_completion',
              'first_input_read_models_execution')


def relation(low, reference, guaranteed, producer_ids, *, comparable, delivered, enabled,
             normal, closed, implied=()):
    """Interpret a lower bound, never a latency or a sampled wall-clock value.

    producer_ids maps same-epoch opposite completion targets to source ordinals.
    A producer constraint does not imply any actual stall.
    """
    try:
        for v in (comparable, delivered, enabled, normal, closed):
            if v is not None and type(v) is not bool:
                return 'INVALID', None, None
        if low is not None and u32(low) >= MOD:
            return 'INVALID', None, None
        for value in (reference, guaranteed):
            if value is not None:
                u32(value)
        if type(producer_ids) is not dict or len(producer_ids)>32:
            return 'INVALID', None, None
        for code, task in producer_ids.items():
            u32(code)
            if u32(task)>=32:
                return 'INVALID', None, None
        if len(set(producer_ids.values()))!=len(producer_ids):
            return 'INVALID', None, None
        if not isinstance(implied,(list,tuple)) or any(u32(t)>=32 for t in implied):
            return 'INVALID', None, None
        if normal is False:
            return 'control_or_exception', None, None
        if normal is None or delivered is not True:
            return 'UNKNOWN', None, None
        if enabled is False:
            return 'disabled', None, None
        if enabled is None or low is None or reference is None:
            return 'UNKNOWN', None, None
        target = recover_target(low,reference)
        if target is None:
            return 'outside_window', None, None
        if not comparable or guaranteed is None:
            return 'UNKNOWN', target, None
        if target <= guaranteed:
            return 'covered', target, None
        if not closed or target not in producer_ids:
            return 'UNKNOWN', target, None
        parent = producer_ids[target]
        return ('transitive' if parent in implied else 'additional'), target, parent
    except (ValueError, TypeError, KeyError, RecursionError):
        return 'INVALID', None, None


def history_steps(accesses, initial, floors):
    """Synthetic history stress fixtures with pre-increment tags and nonempty seeds."""
    table = dict(initial)
    lower = list(floors)
    if len(lower)!=2 or len(accesses)>32:
        raise ValueError('history bounds')
    for (side,index,kind),v in table.items():
        if u32(side)>1 or u32(index)>=32 or kind not in ('R','W'):
            raise ValueError('history key')
        u32(v)
    for v in lower:
        u32(v)
    for side,read,write,prior in accesses:
        if u32(side)>1:
            raise ValueError('engine')
        u32(read),u32(write),u32(prior)
        hits = [v for (engine,index,kind),v in table.items() if engine!=side
                and (write | (read if kind=='W' else 0)) & 1<<index]
        for mask,kind in ((read,'R'),(write,'W')):
            for bit in range(32):
                if mask & 1<<bit:
                    table[side,bit,kind] = prior
        lower[side] = max(lower[side],max(hits,default=0)%MOD)
        yield lower[side]%MOD


def _trajectory(mode, points, trace):
    issued = [{},{}]
    fields, edges = [], []
    group = -1
    for x,y in zip(points,trace):
        side = x['side']
        opposite = 1-side
        if x['group'] != group:
            group = x['group']
            drained = x['before']
        sample = x.get(mode)
        if mode == 'unknown':
            raw = None
        elif mode in ('current','history'):
            raw = y[mode]
        else:
            raw = sample['pair'][opposite] % MOD
        result,target,producer = relation(raw,drained[side],drained[opposite],issued[opposite],
            comparable=True,delivered=True,enabled=True,normal=True,closed=True)
        if result == 'additional':
            edges.append([producer,x['source']])
        elif result != 'covered' and mode != 'unknown':
            raise ValueError('conditional prefix gap: '+result)
        fields.append(dict(issue=x['issue'], source=x['source'], side=side, group=group,
                           command=x['after'][side], reference=drained[side], low=raw,
                           sample=sample, target=target, guaranteed=drained[opposite],
                           relation=result, parent=producer,
                           action='before_any_input_read' if producer is not None else None))
        issued[side][x['after'][side]] = x['source']
    return fields,edges


def project(receipt):
    """Explore once per distinct edge set for this physical artifact."""
    staged, sampling = receipt['staged'], receipt['sampling']
    case = staged['case']
    layout = digest(sampling)
    scenarios, runs = {}, {}
    for mode in MODES:
        rows, edges = _trajectory(mode,sampling['samples'],receipt['dependency']['issues'])
        key = digest([layout,edges]) if edges else None
        if key is not None and key not in runs:
            runs[key] = {b:gated(case,edges,b) for b in ('read','publish')}
        scenarios[mode] = dict(id=digest([layout,list(CONDITIONS),mode,rows]), fields=rows,
            edges=edges if mode!='unknown' else None, run=key,
            basis='UNKNOWN' if mode=='unknown' else ('constrained' if edges else 'original'))
    return dict(entity=layout, conditions=list(CONDITIONS), scenarios=scenarios,
                original=digest(staged), runs=runs, real='UNKNOWN', execution_allowed=False)
