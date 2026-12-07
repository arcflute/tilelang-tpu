# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Bounded deterministic structural proposals. Never transform TIR/C or run it.

This producer uses whole-region reaching definitions and a two-slot heuristic.
The independent verifier uses finite cells and an asynchronous event interpreter.
It is called only AFTER a complete proposal exists, never to guide the search.
"""
from copy import deepcopy
from collections import defaultdict
from .rv_contracts import digest, synthetic_contract, fact
from .rv_lifecycle import original_plan
from .rv_resources import bounds, resource_context, union_bytes
from .taskgraph import native_metadata, region_relation
from .rv_plan_verify import verify_plan


class _Stop(Exception):
    pass


def _events(program, order):
    tasks = {t['name']:t for t in program['tasks']}
    events=[]
    for n in order:
        if any(s['mode'] & 2 for s in tasks[n]['states']):
            events.append({'kind':'configure','task':n})
        events.extend([{'kind':'issue','task':n}, {'kind':'wait','rule':'all','covers':[n],
                       'source':'hypothetical full source/target/configuration wait; compiler-only'}])
    return events


def _flow(program):
    """Reverse whole-region coverage, intentionally unlike the verifier's cells.

    Partial/multiple reaching writes and uncertain aliases are out of this
    producer's scope. The checker remains independently able to inspect them.
    """
    definitions=defaultdict(list); reads={}; uses=defaultdict(set); writes={}
    for t in program['tasks']:
        n=t['name']
        if t['unknown'] or t['source'].get('execution_condition','finite_unconditional') != 'finite_unconditional':
            raise _Stop('unsupported_or_conditional_task:' + n)
        for i,a in enumerate(t['accesses']):
            if a['region'] is None or a['space']=='UNKNOWN' or a['may_alias']:
                raise _Stop('dynamic_region_or_alias:' + n)
            if not a['mode'] & 1:
                continue
            reaching=None
            for key, old in reversed(definitions[a['storage']]):
                if region_relation(old['region'],a['region'])=='proven_disjoint':
                    continue
                if len(old['region'])!=len(a['region']) or not all(x[0]<=y[0] and y[1]<=x[1] for x,y in zip(old['region'],a['region'])):
                    raise _Stop('partial_reaching_definition:' + n)
                reaching=key;break
            if reaching is None and a['space']=='LMEM':
                raise _Stop('local_read_without_definition:' + n)
            reads[n,i]=reaching
            if reaching is not None:
                uses[reaching].add(n)
        for i,a in enumerate(t['accesses']):
            if a['mode'] & 2:
                key=(n,i);definitions[a['storage']].append((key,a));writes[key]=a
    return reads,uses,writes


def _family(obj):
    n=obj['native'] or {}
    # Different expanded objects can share one original/lowered lexical family.
    return n.get('input_lexical_scope') or ((n.get('lexical_scope','')+'|'+obj['id'].split('@')[0])
            if 'allocation_iterations' in n else obj['id'])


def _generate(program, baseline, resource, strategy, max_steps):
    tasks={t['name']:t for t in program['tasks']}; names=list(tasks); index={n:i for i,n in enumerate(names)}
    reads,uses,writes=_flow(program)
    pred={n:set() for n in names}
    for e in baseline['dependencies']:
        local=program['objects'].get(e['storage'],{}).get('space')=='LMEM'
        if local and e['kind'] in ('WAR','WAW'):
            continue  # tentative storage renaming; independent checker decides
        pred[e['destination']].add(e['source'])
    height={}
    for n in reversed(names):
        height[n]=1+max((height[m] for m in names[index[n]+1:] if n in pred[m]),default=0)
    families={}; slots={}; object_family={}
    for key,obj in program['objects'].items():
        if obj['space']!='LMEM':continue
        n=obj['native'];bad,gaps=native_metadata(n)
        if bad or gaps:raise _Stop('native_geometry_unavailable:' + key)
        family=_family(obj);object_family[key]=family
        geometry={k:n.get(k) for k in ('address','bytes_per_lane','alignment','lanes','layout','bank_bytes','bank_count','capacity_per_lane','padding')}
        if family in families and families[family]!=geometry:
            raise _Stop('family_geometry_mismatch:' + family)
        families[family]=geometry;slots[family,0]=n['address']
    q=deepcopy(baseline); q['events']=[]
    remaining={v:set(cs) for v,cs in uses.items()}; locations={}; done=set(); order=[]; steps=0; decisions=[]
    def intervals(loc, remaining_uses, slot_map):
        occupied=[]
        for value,(family,k) in loc.items():
            if remaining_uses.get(value):
                address=slot_map[family,k];occupied.append((address,address+families[family]['bytes_per_lane']))
        return occupied
    def fit(n):
        local_slots=dict(slots); local_locations=dict(locations); bindings=[]; allocs={}
        def slot_address(family,k):
            if (family,k) in local_slots:return local_slots[family,k]
            geometry=families[family];size=geometry['bytes_per_lane'];alignment=geometry['alignment']
            blocked=list(resource['reserved'])+[(addr,addr+families[f]['bytes_per_lane']) for (f,_),addr in local_slots.items()]
            addr=0
            for lo,hi in sorted(blocked):
                addr=(addr+alignment-1)//alignment*alignment
                if addr+size<=lo:break
                if addr<hi:addr=hi
            addr=(addr+alignment-1)//alignment*alignment
            if addr+size>resource['capacity']:raise _Stop('no_address_slot')
            local_slots[family,k]=addr;return addr
        for i,a in enumerate(tasks[n]['accesses']):
            if a['space']!='LMEM':bindings.append(a['storage']+'/v0');continue
            family=object_family[a['storage']]
            old=reads.get((n,i));read_slot=local_locations.get(old) if old else None
            if a['mode'] & 1 and read_slot is None:raise _Stop('producer_not_issued')
            if a['mode'] & 2:
                chosen=None
                for k in range(2):
                    if a['mode']==3 and read_slot!=(family,k):continue
                    occupants=[v for v,location in local_locations.items() if location==(family,k) and remaining.get(v)]
                    if any(remaining[v]-{n} for v in occupants):continue
                    slot_address(family,k);chosen=(family,k);break
                if chosen is None:raise _Stop('two_live_versions')
                local_locations[n,i]=chosen
            else:chosen=read_slot
            _,k=chosen;address=slot_address(family,k)
            aid=a['storage']+'/v'+str(k);bindings.append(aid)
            native=deepcopy(program['objects'][a['storage']]['native']);native['address']=address
            allocs[aid]={'object':a['storage'],'version':k,'space':'LMEM','native':native}
        # Both input reservations and new outputs coexist during the issued op.
        during=intervals(locations,remaining,local_slots)
        for i,a in enumerate(tasks[n]['accesses']):
            if a['space']=='LMEM' and a['mode'] & 2:
                family,k=local_locations[n,i];addr=local_slots[family,k]
                during.append((addr,addr+families[family]['bytes_per_lane']))
        occupied=union_bytes(during)
        if occupied>resource['budget']:raise _Stop('live_budget')
        after={v:cs-{n} for v,cs in remaining.items()}
        pressure=union_bytes(intervals(local_locations,after,local_slots))
        return bindings,allocs,local_slots,local_locations,after,occupied,pressure
    while len(done)<len(names):
        options=[];blocked=[]
        for n in names:
            if n in done or not pred[n]<=done:continue
            steps+=1
            if steps>max_steps:raise _Stop('analysis_step_budget_exhausted')
            try:state=fit(n)
            except _Stop as exc:blocked.append({'task':n,'reason':str(exc)});continue
            # One-step structural dead-end avoidance. This is bounded by the
            # same analysis-step budget; it never invokes the verifier or costs.
            saved=(slots,locations,remaining,done)
            slots,locations,remaining=state[2:5];done=done|{n}
            continuation=len(done)==len(names)
            try:
                for m in names:
                    if m in done or not pred[m]<=done:continue
                    steps+=1
                    if steps>max_steps:raise _Stop('analysis_step_budget_exhausted')
                    try:fit(m)
                    except _Stop:continue
                    continuation=True;break
            finally:slots,locations,remaining,done=saved
            if not continuation:
                blocked.append({'task':n,'reason':'one_step_resource_dead_end'});continue
            t=tasks[n];prepares=any(a['space']=='LMEM' and a['mode']&2 for a in t['accesses']) and not any(a['space']=='LMEM' and a['mode']&1 for a in t['accesses'])
            priority=(0 if prepares else 1,-height[n],index[n]) if strategy=='ready_first' else (state[-1],state[-2],index[n])
            options.append((priority,n,state))
        if not options:raise _Stop('no_structurally_feasible_ready_task:' + str(blocked))
        _,n,state=min(options,key=lambda x:x[0])
        bindings,allocs,slots,locations,remaining,occupied,pressure=state
        q['bindings'][n]=bindings;q['allocations'].update(allocs);done.add(n);order.append(n)
        decisions.append({'task':n,'during_bytes_per_lane':occupied,'after_wait_live_value_bytes_per_lane':pressure,'deferred':blocked})
    q['events']=_events(program,order)
    q['renaming_notes']={'status':'untrusted proposal explanation, not permission to erase dependencies',
                         'max_local_slots_per_family':2,'strategy':strategy,
                         'bindings_changed':[n for n in names if q['bindings'][n]!=baseline['bindings'][n]]}
    return q,{'steps':steps,'decisions':decisions,'slot_addresses':[{'family':f,'slot':k,'address':a} for (f,k),a in slots.items()],
              'wait_policy':'full completion/reuse/visibility/configuration requested after each operation; not claimed real proof'}


def propose_plans(program, contract, context, *, max_candidates=3, max_steps=256):
    """At most baseline + two structural policies, at most 32 finite tasks.

    No timing parameters, engine independence assumptions, or profitability
    selection. A stopped search does not mean no legal plan exists.
    """
    fingerprints=[digest(x) for x in (program,contract,context)]
    output={'schema':1,'compiler_only':True,'applied_to_IR':False,'status':'COMPLETE',
            'input_fingerprints':fingerprints,'candidates':[],'stopped':[],
            'objective':'structural preview only; no hardware timing or optimality claim',
            'limits':{'max_tasks':32,'max_local_versions':2,'max_candidates':max_candidates,'max_steps_per_strategy':max_steps}}
    if type(max_candidates) is not int or not 1<=max_candidates<=3 or type(max_steps) is not int or not 1<=max_steps<=512:
        output.update(status='INVALID_ANALYSIS_BUDGET');return output
    if len(program['tasks'])>32 or any(len(t['accesses'])>64 or len(t['states'])>64 for t in program['tasks']):
        output.update(status='BOUNDED_OR_BLOCKED', original_order_reference={'program_digest':digest(program),'materialized':False})
        output['stopped']=[{'strategy':s,'reason':'task_analysis_budget_exhausted'} for s in ('original_order','ready_first','memory_pressure')]
        return output
    baseline=original_plan(program)
    if context.get('domain')=='synthetic_test':baseline['events']=_events(program,list(baseline['task_sources']))
    def append(label,plan,notes):
        result=verify_plan(program,plan,contract,context).as_dict()
        output['candidates'].append({'strategy':label,'plan':plan,'notes':notes,'verification':result,
                                    'retention':'contract_valid' if result['status']=='VALID_UNDER_CONTRACT' else 'unproven' if result['status']=='UNKNOWN' else 'rejected'})
    append('original_order',baseline,{'wait_policy':'synthetic full waits' if context.get('domain')=='synthetic_test' else 'observed original wrapper wait only'})
    resource,bad,gaps=bounds(program,context)
    for strategy in ('ready_first','memory_pressure'):
        if len(output['candidates'])>=max_candidates:
            output['stopped'].append({'strategy':strategy,'reason':'candidate_budget_exhausted'});continue
        reason=None
        if len(program['tasks'])>32 or any(len(t['accesses'])>64 or len(t['states'])>64 for t in program['tasks']):reason='task_analysis_budget_exhausted'
        elif bad or gaps:reason='resource_context_unavailable:' + ','.join(bad+gaps)
        elif program.get('obligations'):reason='unresolved_program_obligations'
        if reason:
            output['stopped'].append({'strategy':strategy,'reason':reason,'fallback':'original_order_unapplied'});continue
        try:q,notes=_generate(program,baseline,resource,strategy,max_steps)
        except _Stop as exc:
            output['stopped'].append({'strategy':strategy,'reason':str(exc),'fallback':'original_order_unapplied'});continue
        append(strategy,q,notes)
    if output['stopped']:output['status']='BOUNDED_OR_BLOCKED'
    assert fingerprints==[digest(x) for x in (program,contract,context)],'producer mutated its inputs'
    return output


def preview_safely(program, contract, context, *, limits=None, **budget):
    if limits is not None:
        if not isinstance(limits,dict) or any(k not in ('max_candidates','max_steps') for k in limits):
            return {'status':'INVALID_ANALYSIS_BUDGET','compiler_only':True,'applied_to_IR':False,'candidates':[]}
        budget.update(limits)
    try:return propose_plans(program,contract,context,**budget)
    except Exception as exc:
        return {'status':'proposal_failed','compiler_only':True,'applied_to_IR':False,
                'candidates':[],'diagnostics':[type(exc).__name__+': '+str(exc)],
                'meaning':'preview unavailable, not a proof of no legal plans'}


def synthetic_projection(program, *, capacity, budget):
    """EXPLICIT test-only projection; never called automatically by lowering."""
    source_digest=digest(program);p=deepcopy(program)
    assumptions=['declared Copy/Add effects are complete in the finite test model',
                 'distinct external arguments do not alias in this model',
                 'native envelopes are exact full-all-lane occupancies in this model',
                 'all waits grant execution/source/target/visibility/configuration rights',
                 'no reserved regions in the synthetic address space',
                 'capacity and live-byte budget are supplied test parameters, not hardware measurements',
                 'synthetic outstanding-command limit is 32; no engine-count or execution-overlap assertion']
    p['scope']={'target':'synthetic:rv-structure-projection','programming_model':'rv','sdk_id':'synthetic:no-sdk',
                'code_id':'projection:'+source_digest,'runtime_mode':'synthetic'}
    p['projection']={'source_program_digest':source_digest,'source_scope':deepcopy(program['scope']),
                     'assumptions':assumptions,'changed_fields':['scope','external may_alias','native envelope precision','SDK-only global obligation'],
                     'source_IR_preserved_in_task_sources':True}
    p['obligations']=[o for o in p['obligations'] if not isinstance(o,dict) or o.get('domain')!='SDK_internal_effects']
    for t in p['tasks']:
        for a in t['accesses']:
            if a['space']=='GMEM':a['may_alias']=False
            elif a['native']:a['native']['envelope']='exact_full_all_lanes'
    for obj in p['objects'].values():
        if obj['native']:obj['native']['envelope']='exact_full_all_lanes'
    c=synthetic_contract(p['scope'],sorted({t['operation'] for t in p['tasks']}))
    for t in p['tasks']:
        c['instruction_classes'][t['operation']]=fact(t['resource'],'SYNTHETIC',['explicit structure projection assumption'])
    ctx={'domain':'synthetic_test','scope':deepcopy(p['scope']),
         'resources':resource_context(p,capacity=capacity,budget=budget,reserved=[],synthetic=True,outstanding=32)}
    assert digest(program)==source_digest
    return p,c,ctx
