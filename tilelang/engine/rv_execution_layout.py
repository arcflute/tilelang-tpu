# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Secondary, synthetic comparisons of already materialized V2 layouts."""
from copy import deepcopy

from .rv_contracts import digest
from .rv_issue_samples import MODES, validate


def _row(receipt, mode, base, limit):
    shadow = receipt['shadow']
    s = receipt['sampling']
    scenario = receipt['conditional']['scenarios'][mode]
    x = shadow['actual_addresses']
    problem = shadow['native_problem']
    bank = problem['bank_size']
    ops = receipt['staged']['case']['issued']
    inner = masks = banks = 0
    constrained, free = [], []
    for g,group in enumerate(receipt['staged']['case']['groups']):
        if len(group)==2:
            dma,add = group
            if ops[dma]['kind']!='load' or ops[add]['kind']!='add':
                raise ValueError('unsupported mixed group')
            dst = int(ops[dma]['dest'][1:])
            operands = [int(t[1:]) for t in ops[add]['reads']+[ops[add]['dest']]]
            masks += any(a//8192==dst//8192 for a in operands)
            banks += any(a//bank==dst//bank for a in operands)
            if scenario['edges'] is not None:
                (constrained if [dma,add] in scenario['edges'] else free).append(g)
    for op in ops:
        if op['kind']=='add':
            pages = [int(t[1:])//bank for t in op['reads']+[op['dest']]]
            inner += sum(v==u for i,u in enumerate(pages) for v in pages[:i])
    highest = max(v+b['size'] for v,b in zip(x,problem['buffers']))
    fees = [masks,banks,inner,receipt['measured']['reserved'],highest,
            sum(a!=b for a,b in zip(x,base))]
    return dict(layout=s['layout'], text=s['text'], scenario=scenario['id'],
                positions=x, edges=scenario['edges'], restricted=constrained,
                unordered=free, costs=fees, live=receipt['measured']['active'],
                fits=limit is None or highest<=limit)


def _pick(rows, policy, mode):
    original = rows[0]
    admissible = [r for r in rows if r['fits']]
    if not original['fits']:
        raise ValueError('reference outside synthetic end limit')
    if mode=='unknown':
        return original, 'unresolved'
    def key(r):
        return r['costs'],r['positions']
    if policy=='dependency':
        prior = set(map(tuple,original['edges']))
        options = [r for r in admissible if set(map(tuple,r['edges'])) < prior]
        if options:
            return min(options,key=lambda r:(len(r['edges']),key(r))), 'strict_edge_reduction'
        return original, 'no_strict_edge_reduction'
    options = [r for r in admissible if r['edges']==original['edges']]
    winner = min(options,key=key)
    return winner, ('geometry_at_equal_edges' if winner is not original else 'retain_geometry')


def choose(receipt, comparison, options):
    """No new address attempts here. Proposals and all native replays are shared."""
    validate(options)
    base = receipt['shadow']['actual_addresses']
    presentations = {}
    report = dict(request=options, plan=receipt['plan_digest'], real='retain_native',
                  domain='synthetic_test', execution_allowed=False)
    if 'sampling' not in receipt:
        if comparison['trials']:
            raise ValueError('unbound baseline')
        return dict(report,reason='outside_sampled_v2',selected='baseline')
    for mode in MODES:
        rows = [_row(r,mode,base,options['max_end']) for r in [receipt]+comparison['trials']]
        policies = {}
        for name in ('dependency','geometry'):
            winner, reason = _pick(rows,name,mode)
            policies[name] = dict(layout=winner['layout'],reason=reason)
        comparable = [r for r in rows if r['fits'] and r['edges']==rows[0]['edges']]
        frontier = [r['layout'] for r in comparable if not any(
            t['costs']!=r['costs'] and all(x<=y for x,y in zip(t['costs'],r['costs']))
            for t in comparable)]
        presentations[mode] = dict(layouts=rows, policies=policies, frontier=frontier)
    actual = presentations[options['mode']]
    index = next(i for i,r in enumerate(actual['layouts'])
                 if r['layout']==actual['policies'][options['policy']]['layout'])
    return deepcopy(dict(report,scenarios=presentations,selected=index-1 if index else 'baseline',
                         chosen=actual['layouts'][index], reason=actual['policies'][options['policy']]['reason']))
