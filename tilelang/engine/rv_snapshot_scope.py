# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Bounded, non-executable control IR over checked RV issue boundaries."""
from copy import deepcopy
from itertools import combinations
from time import monotonic

from .rv_contracts import digest
from .rv_execution_edges import relation
from .rv_issue_samples import SUBJECT, propagate
from .rv_mixed_completion import gated
from .rv_snapshot_check import VERSION, validate


def _available(receipt, mode, request):
    if not receipt.get('sampling'):
        return [], 'outside_v2'
    if mode != 'current':
        return [], 'unbound' if mode == 'unknown' else 'no_current_scope'
    guards = request['conditions'].values()
    if False in guards:
        return [], 'incompatible_condition'
    if None in guards:
        return [], 'unknown_condition'
    case = receipt['staged']['case']
    if case['credits'] != 2 or case['limits'] != {'dma':1, 'arithmetic':1}:
        return [], 'class_limits'
    available = []
    for g, members in enumerate(case['groups']):
        if len(members) != 2 or not g or g in request['excluded']:
            continue
        a,b = [case['issued'][i] for i in members]
        if (a['kind']=='load' and b['kind']=='add' and
                not set(a['fields']).intersection(b['fields']) and
                a['dest'] not in b['reads']+[b['dest']] and b['dest'] not in a['reads']):
            available.append(g)
    return available, 'eligible' if available else 'no_group'


def _materialize(points, groups, artifact):
    controls = []
    for g in groups:
        a,b = [row for row in points if row['group']==g]
        for kind,left,right in (('open',points[a['rank']-1]['marker'],a['configure']),
                                ('close',b['issue'],b['marker'])):
            controls.append(dict(id='control/'+str(len(controls)), kind=kind, group=g,
                                 left=left, right=right, artifact=artifact))
    return controls


def _consume(points, controls):
    """Project host actions onto field selection. Only a marker advances D."""
    counters = points[0]['before'][:]
    drained = counters[:]
    committed, selected = None, False
    issued = [{},{}]
    opening = {e['right']:e for e in controls if e['kind']=='open'}
    closing = {e['left']:e for e in controls if e['kind']=='close'}
    actions, reads, edges = [],[],[]
    generation = 0
    for i,row in enumerate(points):
        if row['configure'] in opening:
            node = opening[row['configure']]
            generation += 1
            sampled = counters[:]
            actions.append([node['id'],'read_pair',sampled])
            selected = True
            actions.append([node['id'],'set_selector'])
            committed = dict(generation=generation, pair=sampled, origin=node['id'])
            actions.append([node['id'],'commit',committed])
        side = row['side']
        other = 1-side
        source = committed['pair'] if selected else counters
        field = source[other] % (1<<20)
        status,target,parent = relation(field,drained[side],drained[other],issued[other],
            comparable=True, delivered=True, enabled=True, normal=True, closed=True)
        if status == 'additional':
            edges.append([parent,row['source']])
        elif status != 'covered':
            raise ValueError('unresolved counter trajectory')
        if counters != row['before']:
            raise ValueError('counter discontinuity')
        reads.append(dict(issue=row['issue'], source=row['source'], active=selected,
                          resident=committed, low=field, target=target, parent=parent,
                          guaranteed=drained[other], mode='snapshot' if selected else 'current'))
        counters[side] += 1
        issued[side][counters[side]] = row['source']
        if row['issue'] in closing:
            node = closing[row['issue']]
            selected = False
            actions.append([node['id'],'clear_selector_after_return',generation])
        if i+1 == len(points) or row['marker'] != points[i+1]['marker']:
            if selected:
                raise ValueError('scope crosses marker')
            drained = counters[:]
    return actions, reads, edges, committed


def _continuity(receipt):
    # A synthetic subject identifier, never an assertion about a real worker.
    binding = receipt['sampling']['subject']
    identity = dict.fromkeys(SUBJECT, binding)
    identity.update(core=0, worker=0, lifetime=1, epoch=1, accepted=True)
    for window in receipt['intervals']['windows']:
        for mode in ('current','snapshot'):
            sample = dict(origin='local',generation=window['events'][0],pair=window['before'])
            a = dict(identity,mode=mode,sample=sample,pair=window['before'])
            b = dict(a,pair=window['if_accepted'])
            # Only the no-reset equivalence class, not a measured threshold.
            test = propagate(a,b,2**32-1,['configure','saturate','round'])
            if test['status'] != 'CONDITIONAL':
                raise ValueError('unproved local counter transition')


def _search(points, available, artifact, request, prior, paired=False):
    rows = []
    limited = False
    end = monotonic()+(2.5 if paired else 5)
    for count in range(min(len(available),request['actions']//2)+1):
        for combo in combinations(available,count):
            if len(rows) == request['plans']:
                limited = True
                break
            if monotonic() > end:
                raise TimeoutError('BOUNDED control subset search')
            controls = _materialize(points,combo,artifact)
            _,_,edges,_ = _consume(points,controls)
            if not set(map(tuple,edges)) <= set(map(tuple,prior)):
                raise ValueError('new execution constraint')
            rows.append(dict(groups=list(combo),edges=edges,actions=len(controls)))
        if limited:
            break
    # Under these full cuts each scope removes just its own edge. Retain
    # incomparable sets explicitly, including the cheaper empty control plan.
    sets = [set(map(tuple,row['edges'])) for row in rows]
    frontier = [i for i,r in enumerate(rows) if not any(
        q['actions']<=r['actions'] and sets[j]<=sets[i] and
        (q['actions']<r['actions'] or sets[j]!=sets[i]) for j,q in enumerate(rows))]
    winner = min(frontier,key=lambda i:(len(sets[i]),rows[i]['actions'],rows[i]['groups']))
    return rows,frontier,winner,limited


def plan(receipt, choice, request, *, _paired=False):
    """Run only on the exact winning entity. Never lower controls into C."""
    validate(request)
    mode = choice['request']['mode']
    artifact = digest([digest(receipt),choice,request])
    available,reason = _available(receipt,mode,request)
    result = dict(version=VERSION, artifact=artifact, eligible=available, reason=reason,
                  execution_allowed=False, real='UNKNOWN', SDK_wait_binding='UNBOUND',
                  domain='synthetic_test', controls=[], selected=None)
    if reason != 'eligible':
        return dict(result,status='UNKNOWN' if reason in ('unbound','unknown_condition')
                    else 'NOT_APPLICABLE')
    _continuity(receipt)
    points = receipt['sampling']['samples']
    prior = choice['chosen']['edges']
    rows,frontier,winner,limited = _search(points,available,artifact,request,prior,_paired)
    controls = _materialize(points,rows[winner]['groups'],artifact)
    actions,reads,edges,residue = _consume(points,controls)
    if edges != rows[winner]['edges']:
        raise ValueError('materialized controls differ from ranking')
    case = receipt['staged']['case']
    run = gated(case,edges,'read')
    if run['status'] != 'VALID_UNDER_CONTRACT':
        raise ValueError('control data projection: '+run['status'])
    text = ['shadow only '+artifact] + [
        f"{e['id']} {e['kind']} group={e['group']} between={e['left']}/{e['right']}"
        for e in controls]
    removed = [e for e in prior if e not in edges]
    current = receipt['conditional']
    original = current['runs'][current['scenarios']['current']['run']]['read']
    witnesses = [dict(w, blocked=False) for w in original['witnesses']
                 if any(w['action'][1]==child for _,child in removed)]
    result.update(status='BOUNDED' if limited else 'CONDITIONAL', controls=controls,
        before=prior, after=edges, actions=actions, reads=reads, residual=residue,
        removed=removed, enabled_reads=witnesses, text='\n'.join(text)+'\n',
        candidates=rows, frontier=frontier, selected=winner, projection=run)
    return deepcopy(result)
