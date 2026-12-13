# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Verify a control overlay on a previously checked, strongly drained V2 entity."""
from .rv_contracts import digest
from .rv_execution_check import reference, check_intervals, _dag
from .rv_mapping_types import wire_equal
from .rv_native_facts import need

VERSION = 'synthetic-snapshot-scopes-v1'
GUARDS = ('selector_enabled', 'idle', 'same_live_subject', 'same_epoch', 'no_reset',
          'exclusive_writers', 'no_reentry', 'atomic_observation', 'snapshot_commits',
          'residue_unobservable', 'normal_accept_and_return', 'drained_prefix',
          'no_implicit_interference', 'return_precedes_wait')


def validate(request):
    need(type(request) is dict and set(request)=={
        'version','domain','conditions','actions','plans','excluded'} and
        request['version']==VERSION and request['domain']=='synthetic_test', 'control scope')
    facts = request['conditions']
    need(type(facts) is dict and set(facts)==set(GUARDS) and
         all(type(v) is bool or v is None for v in facts.values()), 'control conditions')
    for key,lo,hi in [('actions',0,32),('plans',1,256)]:
        need(type(request[key]) is int and lo<=request[key]<=hi, 'control budget')
    excluded = request['excluded']
    need(type(excluded) is list and len(excluded)<=32 and
         all(type(g) is int and 0<=g<32 for g in excluded) and
         excluded==sorted(set(excluded)), 'control exclusions')


def _groups(r, mode, request):
    if 'sampling' not in r:
        return [], 'outside_v2'
    need(check_intervals(r,r['intervals']), 'sample intervals')
    if mode != 'current':
        return [], 'unbound' if mode=='unknown' else 'no_current_scope'
    for key in GUARDS:
        if request['conditions'][key] is False:
            return [], 'incompatible_condition'
    if not all(request['conditions'].values()):
        return [], 'unknown_condition'
    stage = r['staged']
    case = stage['case']
    if case['credits'] != 2 or not wire_equal(case['limits'],dict(dma=1,arithmetic=1)):
        return [], 'class_limits'
    need(case['profile']=='P0' and stage['weak'] is None and
         stage['status']=='VALID_UNDER_CONTRACT' and stage['terminals']==1 and
         wire_equal(stage['cut_sizes'],[1]*len(case['groups'])), 'unsafe cut')
    # Recover ranges from the observed C, not the proposed scope list.
    eligible = []
    start = 0
    ops = r['shadow']['allocated_facts']['operations']
    for g,mark in enumerate(r['shadow']['C_check']['waits']):
        end = mark['after_nodes']
        if end-start == 2:
            load,add = ops[start:end]
            a,b = [case['issued'][i] for i in case['groups'][g]]
            need([i['space'] for i in load['accesses']]==['GMEM','LMEM'] and
                 [i['space'] for i in add['accesses']]==['LMEM']*3 and
                 load['accesses'][1]['owner'] not in [v['owner'] for v in add['accesses']]
                 and set(a['fields']).isdisjoint(b['fields']), 'group hazard')
            if start and g not in request['excluded']:
                eligible.append(g)
        start = end
    need(start==len(ops), 'incomplete wait coverage')
    return eligible, 'eligible' if eligible else 'no_group'


def _readback(r, controls, artifact, groups):
    """Derive actions by the marker cuts, then replay each physical issue."""
    waits = r['shadow']['C_check']['waits']
    rows = r['sampling']['samples']
    original = r['conditional']['scenarios']['current']['fields']
    counter = rows[0]['before'][:]
    offset, generation = 0,0
    actions, reads, edges = [],[],[]
    stale = None
    text = ['shadow only '+artifact]
    for g,wait in enumerate(waits):
        end = wait['after_nodes']
        cut = counter[:]
        active = g in groups
        if active:
            generation += 1
            left = waits[g-1]['event_id']
            right = wait['event_id']
            for j,(kind,idx) in enumerate((('open',left),('close',right-1))):
                n = 2*generation-2+j
                ident = 'control/'+str(n)
                need(wire_equal(controls[n],dict(kind=kind,id=ident,left=idx,right=idx+1,
                                                group=g,artifact=artifact)), 'boundary')
                text.append(f'{ident} {kind} group={g} between={idx}/{idx+1}')
                if not j:
                    stale = dict(origin=ident,generation=generation,pair=cut)
                    actions.extend([[ident,'read_pair',cut],[ident,'set_selector'],
                                    [ident,'commit',stale]])
        for k in range(offset,end):
            row = rows[k]
            side = row['side']
            peer = 1-side
            need(wire_equal(counter,row['before']), 'counter before')
            target = cut[peer] if active else counter[peer]
            need(-(1<<19)<=target-cut[side]<(1<<19), 'window')
            parent = None
            if target > cut[peer]:
                parent, = [x['source'] for x in rows[offset:k] if x['side']==peer
                           and x['after'][peer]==target]
                edges.append([parent,row['source']])
            reads.append(dict(issue=row['issue'],source=row['source'],active=active,resident=stale,
                              low=target & 0xfffff,target=target,parent=parent,guaranteed=cut[peer],
                              mode='snapshot' if active else 'current'))
            need(original[k]['target']==counter[peer], 'changed current reference')
            counter[side] += 1
            need(wire_equal(counter,row['after']), 'counter after')
        if active:
            actions.append([ident,'clear_selector_after_return',generation])
        offset = end
    need(len(controls)==2*generation and offset==len(rows), 'dangling control')
    return dict(actions=actions,reads=reads,after=edges,residual=stale,text='\n'.join(text)+'\n')


def _enumerate(available, prior, request, groups):
    # Within this profile, sampling at a full cut removes exactly the
    # corresponding one-producer edge. No information is propagated by close.
    need(len(available)<=16, 'group bound')
    masks = sorted((m for m in range(1<<len(available))
                    if 2*m.bit_count()<=request['actions']),
                   key=lambda m:(m.bit_count(),tuple(i for i in range(len(available)) if m>>i&1)))
    rows = []
    for mask in masks[:request['plans']]:
        selected = [g for j,g in enumerate(available) if mask>>j&1]
        removed = [groups[g] for g in selected]
        need(all(e in prior for e in removed), 'no strict producer edge')
        rows.append(dict(groups=selected,actions=2*len(selected),
                         edges=[e for e in prior if e not in removed]))
    # Equal budgets remove distinct sets. A proper subset costs more actions.
    winner = next(i for i,row in enumerate(rows) if len(row['edges'])==len(rows[-1]['edges']))
    return rows,winner,len(rows)<len(masks)


def _enabled(case, edges, removed, probes):
    # Check the formerly blocked action on the new predecessor graph. The
    # prefix must still lack the corresponding publication and be reachable.
    graph = {}
    for g,members in enumerate(case['groups']):
        local = _dag(g,members,case['issued'],edges,'read')
        if g:
            local['configure',members[0]].add(('leave_wait',g-1))
        graph.update(local)
    required = {('read'+str(j),child):parent for parent,child in removed
                for j in range(len(case['issued'][child]['reads']))}
    need(type(probes) is list and len(probes)==len(required), 'removed edge coverage')
    for p in probes:
        done = set()
        for name,i in p['prefix']:
            node = (name,i)
            need(type(i) is int and node not in done and graph[node]<=done, 'illegal prefix')
            done.add(node)
        action = tuple(p['action'])
        parent = required.pop(action)
        need(type(action[1]) is int and action not in done and graph[action]<=done and
             ('publish',parent) not in done and wire_equal(p,dict(action=list(action),
                missing=[parent],prefix=p['prefix'],blocked=False)), 'unavailable read')


def check(receipt, choice, request, result):
    """Called after the independent M40 check and the exact selection binding."""
    try:
        validate(request)
        s = receipt['shadow']
        mode = choice['request']['mode']
        need(choice['plan']==receipt['plan_digest'] and receipt['status']=='OBSERVED'
             and choice['execution_allowed'] is False, 'control source')
        if 'sampling' in receipt:
            row = choice['chosen']
            need(row['layout']==digest(s['schedule_after_address']) and
                 row['text']==digest(s['schedule_source']) and
                 wire_equal(row['positions'],s['actual_addresses']) and
                 row['scenario']==receipt['conditional']['scenarios'][mode]['id'],
                 'foreign control parent')
        artifact = digest([digest(receipt),choice,request])
        available,reason = _groups(receipt,mode,request)
        expected = dict(version=VERSION,artifact=artifact,eligible=available,reason=reason,
            execution_allowed=False,real='UNKNOWN',SDK_wait_binding='UNBOUND',
            domain='synthetic_test',controls=[],selected=None)
        if not available:
            expected['status'] = ('UNKNOWN' if reason in ('unknown_condition','unbound')
                                  else 'NOT_APPLICABLE')
        else:
            stage = receipt['staged']
            case = stage['case']
            prior = receipt['conditional']['scenarios']['current']['edges']
            need(wire_equal(prior,choice['chosen']['edges']), 'baseline execution edges')
            rows,winner,limited = _enumerate(available,prior,request,case['groups'])
            controls = result['controls']
            projection = _readback(receipt,controls,artifact,rows[winner]['groups'])
            edges = projection['after']
            need(wire_equal(edges,rows[winner]['edges']), 'changed constraint')
            run = result['projection']
            if run['status']=='BOUNDED':
                return 'BOUNDED'
            need(type(run['witnesses']) is list and bool(run['witnesses'])==bool(edges),
                 'wrong boundary probe list')
            removed = [e for e in prior if e not in edges]
            _enabled(case,edges,removed,result['enabled_reads'])
            ref = reference(case,edges,'read',run['witnesses'])
            # All model fields excluding ordering remain identical to the
            # unrestricted, previously checked data path.
            same = {k:v for k,v in stage.items() if k not in
                    ('case','inputs','domain','real','execution_allowed')}
            same.update(ref,boundary='read',edges=edges,deadlock=False,exhaustive=True,
                        witnesses=run['witnesses'])
            expected.update(projection, candidates=rows, frontier=list(range(len(rows))),
                selected=winner, removed=removed, enabled_reads=result['enabled_reads'], controls=controls,
                status='BOUNDED' if limited else 'CONDITIONAL', projection=same,before=prior)
        need(wire_equal(result,expected), 'altered scope or projection')
        return 'MATCHED'
    except TimeoutError:
        return 'BOUNDED'
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError):
        return 'INVALID'
