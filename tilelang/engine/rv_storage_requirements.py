# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Finite storage implementation requests, not an IR transformation.

The producer uses M4's whole-region flow. The checker instead consumes M2's
independent cell history and verifies sites, coverage and ownership explicitly.
Neither function creates storage, rewrites an access, or grants execution.
"""
from copy import deepcopy
from collections import Counter
from .rv_contracts import digest, known
from .rv_mapping_types import wire_equal
from .rv_plan_verify import verify_plan

PLACEMENT = 'UNSELECTED; must dominate all listed uses and their asynchronous releases'
SCOPE_MEANING = 'minimum logical retention only; async release constraints may extend this scope'
CONDITIONS = [
    'allocation must dominate the listed iteration-specific sites and outlive every async use',
    'future native addresses require plan rebinding and independent revalidation',
    'data storage does not establish configuration, visibility, effects or command credits',
]

GEOMETRY = ('address','bytes_per_lane','lanes','alignment','layout','bank_bytes','bank_count','padding')


def _geometry(native):
    return {k:(native or {}).get(k) for k in GEOMETRY}


def _uid(name, operand):
    return name + '/operand' + str(operand)


def _inputs(p,q,c,ctx,index,source):
    return [digest(x) for x in (p,q,c,ctx,index,source)]


def _scope(p,index,source):
    """Scope/schema preconditions only; no candidate legality decision."""
    gaps=[]
    if index.get('kind')!='RV_TIR_ALLOCATION_USE_INDEX' or index.get('program_digest')!=digest(source):
        return ['IR_index_source_mismatch']
    if digest(p)!=digest(source) and p.get('projection',{}).get('source_program_digest')!=digest(source):
        return ['projection_source_mismatch']
    if len(p['tasks'])>32 or not p['tasks']:gaps.append('task_count_outside_finite_scope')
    if index.get('diagnostics'):gaps.append('ambiguous_or_unknown_IR_sites')
    for t in p['tasks']:
        modes = {'tl.tpu.copy': [1, 2], 'tl.tpu.add': [2, 1, 1]}.get(t['operation'])
        if (not modes or t['unknown'] or not wire_equal([a['mode'] for a in t['accesses']], modes)
                or len(index['task_uses'].get(t['name'], [])) != len(modes)):
            gaps.append('unsupported_operation_or_arity');continue
        if t['operation'] == 'tl.tpu.add' and any(a['space'] != 'LMEM' for a in t['accesses']):
            gaps.append('Add_requires_three_local_operands')
        for i,a in enumerate(t['accesses']):
            if a['may_alias'] or a['region'] is None:gaps.append('alias_or_dynamic_region')
            site=index['task_uses'].get(t['name'],[])
            if len(site)<=i:gaps.append('missing_IR_use');continue
            u=site[i]
            if any(not wire_equal(u[k],v) for k,v in (('origin',t['origin']),('iteration',t['iteration']),
                    ('storage',a['storage']),('mode',a['mode']),('space',a['space']),('region',a['region']))):
                gaps.append('IR_use_program_mismatch')
            if a['space']!='LMEM':continue
            if not u.get('input_family') or set(u.get('sites',{}))!={'input','before_address','after_address'}:
                gaps.append('allocation_family_or_stage_link_unknown');continue
            for stage,loc in u['sites'].items():
                records=index['stages'][stage]
                static=[x for x in records['uses'] if x['id']==loc['id']]
                if len(static)!=1 or any(not wire_equal(loc.get(k),v) for k,v in static[0].items()):
                    gaps.append('static_use_selector_mismatch')
                if len(loc['iteration_bindings'])!=len(loc['enclosing_loops']):
                    gaps.append('iteration_selector_missing')
                for lb,loop in zip(loc['iteration_bindings'],loc['enclosing_loops']):
                    if (lb['loop_path']!=loop['path'] or lb['minimum']!=loop['min'] or
                        lb['extent']!=loop['extent'] or type(lb['ordinal']) is not int):
                        gaps.append('iteration_selector_mismatch')
                    if stage=='after_address' and dict(t['iteration']).get(loop['semantic_id'])!=lb['ordinal']:
                        gaps.append('iteration_instance_mismatch')
                alloc=[x for x in records['allocations'] if x['id']==loc.get('allocation')]
                buf=[x for x in records['buffers'] if x['id']==loc['buffer']]
                if len(alloc)!=1 or len(buf)!=1 or alloc[0]['data_var']!=loc['data_var'] or buf[0]['data_var']!=loc['data_var']:
                    gaps.append('allocation_Var_identity_missing');continue
                if alloc[0].get('unconditional') is not True:gaps.append('conditional_allocation_unsupported')
                if stage=='input' and alloc[0]['id']!=u['input_family']:gaps.append('input_family_mismatch')
                if loc['call_path'][:len(alloc[0]['body_path'])]!=alloc[0]['body_path']:
                    gaps.append('use_outside_lexical_allocation')
                if (buf[0]['dtype']!='float16' or len(buf[0]['shape'])!=2 or
                    any(type(x) is not int for x in buf[0]['shape']) or
                    not wire_equal(a['region'],[[0,x] for x in buf[0]['shape']]) or buf[0]['strides'] or buf[0]['elem_offset']!='0'):
                    gaps.append('partial_or_nontrivial_local_view_unsupported')
            if not a.get('native') or not u.get('observed_native'):
                gaps.append('native_geometry_unavailable')
            if not wire_equal(_geometry(a['native']),_geometry(u['observed_native'])):
                gaps.append('program_native_geometry_changed')
    families={}
    for anchors in index['task_uses'].values():
        for u in anchors:
            if u.get('input_family'):
                for stage,site in u['sites'].items():
                    families.setdefault((u['input_family'],stage),set()).add(site.get('allocation'))
    if any(len(ids)!=1 for ids in families.values()):
        gaps.append('multiple_lowered_allocations_per_input_family')
    return sorted(set(gaps))


def describe_storage_requirements(p,q,c,ctx,index,source):
    """Describe exact finite use selectors and slots for a future IR consumer."""
    from .rv_plan_proposals import _flow, _Stop
    out={'schema':1,'kind':'RV_STORAGE_IMPLEMENTATION_REQUIREMENTS',
         'inputs':_inputs(p,q,c,ctx,index,source),'domain':ctx.get('domain'),
         'applied_to_IR':False,'execution_allowed':False,'fixed_addresses_required':False,
         'projection':deepcopy(p.get('projection')),'slots':[],'values':[],'uses':[],
         'unused_local_entries':[],'diagnostics':_scope(p,index,source)}
    if out['diagnostics']:out['status']='UNSUPPORTED_OR_UNKNOWN';return out
    try:reads,_,writes=_flow(p)
    except _Stop as exc:
        out.update(status='UNSUPPORTED_OR_UNKNOWN',diagnostics=[str(exc)]);return out
    tasks={t['name']:t for t in p['tasks']}
    positions={e['task']:i for i,e in enumerate(q['events']) if e['kind']=='issue'}
    slots={};used=set();by_use={}
    for event,e in enumerate(q['events']):
        if e['kind']!='issue':continue
        t=tasks[e['task']]
        for i,a in enumerate(t['accesses']):
            if a['space']!='LMEM':continue
            aid=q['bindings'][t['name']][i];allocation=q['allocations'][aid];used.add(aid)
            anchor=deepcopy(index['task_uses'][t['name']][i]);family=anchor['input_family']
            geom=_geometry(allocation['native']);key=digest([family,geom]);sid='slot:'+key
            slot=slots.setdefault(sid,{'id':sid,'input_family':family,'hypothetical_geometry':geom,
                'fixed_address_required':False,'binding_ids':[],'use_ids':[],'value_ids':[],
                'allocation_templates':{},'observed_native':[],'candidate_native':[],
                'materialization':'EXISTING_ALLOCATION_TEMPLATE','scope_loops_to_outlive':[],
                'placement':PLACEMENT,'scope_meaning':SCOPE_MEANING})
            if aid not in slot['binding_ids']:slot['binding_ids'].append(aid)
            for stage,loc in anchor['sites'].items():
                record=next(x for x in index['stages'][stage]['allocations'] if x['id']==loc['allocation'])
                slot['allocation_templates'][stage]=deepcopy(record)
            if not wire_equal(geom,_geometry(anchor['observed_native'])):slot['materialization']='UNMATERIALIZED_STORAGE_SLOT'
            slot['observed_native'].append(deepcopy(anchor['observed_native']));slot['candidate_native'].append(deepcopy(allocation['native']))
            uid=_uid(t['name'],i);slot['use_ids'].append(uid)
            required=['source_reusable'] if a['mode']==1 else ['execution_complete','target_reusable']
            waits=[{'event':j,'rule':w['rule'],'required_rights':required,
                    'known_rights':{right:known(c.get('waits',{}).get(w['rule'],{}).get('facts',{}).get(right),c) for right in required}}
                   for j,w in enumerate(q['events']) if j>event and w['kind']=='wait' and t['name'] in w['covers']]
            row={'id':uid,'task':t['name'],'operand':i,'event':event,'binding':aid,'version':allocation['version'],
                 'slot':sid,'IR_use':anchor,'differs_from_observed_geometry':not wire_equal(geom,_geometry(anchor['observed_native'])),
                 'release':{'required_rights':required,'candidate_waits':waits,
                            'issue_is_not_release':True,'meaning':'conditional on the separately checked contract and wait coverage'}}
            out['uses'].append(row);by_use[t['name'],i]=row
    for key,a in writes.items():
        if a['space']!='LMEM' or key not in by_use:continue
        definition=by_use[key];consumers=[by_use[k]['id'] for k,v in reads.items() if v==key and k in by_use]
        vid=key[0]+'/w'+str(key[1]);slot=slots[definition['slot']];slot['value_ids'].append(vid)
        end=max([definition['event']]+[u['event'] for u in out['uses'] if u['id'] in consumers])
        value={'id':vid,'definition':definition['id'],'consumers':consumers,'slot':definition['slot'],
               'logical_retention':{'from_issue':definition['event'],'through_consumer_issue':end,
                                    'not_an_asynchronous_release':True},'crossed_lowered_loops':[]}
        loc=definition['IR_use']['sites']['after_address']
        for lb in loc['iteration_bindings']:
            # A later iteration appearing before the old value's consumer
            # requires a lifetime outside that lowered iteration's allocation.
            foreign=False
            for e in q['events'][definition['event']+1:end]:
                if e['kind']!='issue':continue
                for au in index['task_uses'][e['task']]:
                    for ob in au['sites'].get('after_address',{}).get('iteration_bindings',[]):
                        if ob['loop_path']==lb['loop_path'] and ob['ordinal']!=lb['ordinal']:foreign=True
            if foreign:
                value['crossed_lowered_loops'].append(lb['loop_path'])
                if lb['loop_path'] not in slot['scope_loops_to_outlive']:slot['scope_loops_to_outlive'].append(lb['loop_path'])
        out['values'].append(value)
    for u in out['uses']:
        slot=slots[u['slot']]
        u['future_binding_action']=('BIND_UNMATERIALIZED_SLOT' if u['differs_from_observed_geometry']
            else 'RESOLVE_SCOPE_AND_REBIND' if slot['scope_loops_to_outlive'] else 'PRESERVE_ORIGINAL_USE')
    out['slots']=list(slots.values())
    out['unused_local_entries']=[{'binding':aid,'allocation':deepcopy(a),'reason':'not referenced by any candidate issue operand'}
                                for aid,a in q['allocations'].items() if a['space']=='LMEM' and aid not in used]
    out['status']='DESCRIBED_NOT_MATERIALIZED'
    out['conditions']=list(CONDITIONS)
    out['simultaneous_values']=[
        [a['id'],b['id']] for i,a in enumerate(out['values']) for b in out['values'][i+1:]
        if max(a['logical_retention']['from_issue'],b['logical_retention']['from_issue'])
        <= min(a['logical_retention']['through_consumer_issue'],b['logical_retention']['through_consumer_issue'])]
    return out


def check_storage_requirements(p,q,c,ctx,index,source,request):
    """Independent consumer: cell reaching values + TIR index, not _flow.

    Does not call describe_storage_requirements or rerun its slot proposal.
    Identity checks are supplemented with coverage/geometry/use checks below.
    """
    bad=[];gaps=[]
    def require(ok,rule,detail=None):
        if not ok:bad.append({'rule':rule,'detail':detail})
    validation=verify_plan(p,q,c,ctx).as_dict()
    try:
        require(request.get('inputs')==_inputs(p,q,c,ctx,index,source),'storage_request_inputs_changed')
        require(request.get('kind')=='RV_STORAGE_IMPLEMENTATION_REQUIREMENTS' and request.get('schema')==1,'storage_request_schema')
        require(request.get('applied_to_IR') is False and request.get('execution_allowed') is False and
                request.get('fixed_addresses_required') is False,'storage_request_cannot_apply')
        require(request.get('domain')==ctx.get('domain') and wire_equal(request.get('projection'),p.get('projection')),'storage_request_domain_changed')
        gaps.extend(_scope(p,index,source))
        if gaps:
            require(request.get('status')=='UNSUPPORTED_OR_UNKNOWN' and not any(request.get(k) for k in ('slots','uses','values')),
                    'unsupported_scope_claimed_precise')
        else:
            require(request.get('status')=='DESCRIBED_NOT_MATERIALIZED','storage_materialization_claim')
            require(request.get('conditions')==CONDITIONS,'implementation_conditions_removed')
            require(set(request)=={'schema','kind','inputs','domain','applied_to_IR','execution_allowed',
                'fixed_addresses_required','projection','slots','values','uses','unused_local_entries',
                'diagnostics','status','conditions','simultaneous_values'},'unrecognized_storage_request_field')

            tasks={t['name']:t for t in p['tasks']};events={e['task']:j for j,e in enumerate(q['events']) if e['kind']=='issue'}
            expected={_uid(n,i):(n,i,a) for n in events for i,a in enumerate(tasks[n]['accesses']) if a['space']=='LMEM'}
            uses={u['id']:u for u in request['uses']};slots={s['id']:s for s in request['slots']}
            require(len(uses)==len(request['uses']) and set(uses)==set(expected),'used_operand_coverage')
            require(len(slots)==len(request['slots']),'duplicate_storage_slot')
            used_aids={q['bindings'][n][i] for n,i,_ in expected.values()}
            unused={aid:a for aid,a in q['allocations'].items() if a['space']=='LMEM' and aid not in used_aids}
            require(len(request['unused_local_entries'])==len(unused) and
                    {x['binding']:x['allocation'] for x in request['unused_local_entries']}==unused,'unused_allocation_coverage')
            slot_uses=Counter(x for s in slots.values() for x in s['use_ids'])
            require(slot_uses==Counter(expected.keys()),'storage_slot_use_partition')
            for uid,(n,i,a) in expected.items():
                u=uses[uid];aid=q['bindings'][n][i];alloc=q['allocations'][aid];anchor=index['task_uses'][n][i]
                require(set(u)=={'id','task','operand','event','binding','version','slot','IR_use',
                    'differs_from_observed_geometry','release','future_binding_action'},
                    'unrecognized_storage_use_field',uid)
                s=slots[u['slot']]
                require(u['task']==n and u['operand']==i and u['binding']==aid and u['version']==alloc['version'] and u['event']==events[n], 'binding_use_identity',uid)
                require(wire_equal(u['IR_use'],anchor),'IR_use_locator_changed',uid)
                require(s['input_family']==anchor['input_family'] and wire_equal(s['hypothetical_geometry'],_geometry(alloc['native'])), 'slot_owner_or_geometry',uid)
                require(s['id']=='slot:'+digest([anchor['input_family'],_geometry(alloc['native'])]),'slot_identity',uid)
                require(uid in s['use_ids'] and aid in s['binding_ids'],'slot_binding_missing',uid)
                require(u['differs_from_observed_geometry']==(not wire_equal(_geometry(alloc['native']),_geometry(anchor['observed_native']))),'rebind_action_mismatch',uid)
                rights=['source_reusable'] if a['mode']==1 else ['execution_complete','target_reusable']
                require(u['release']['required_rights']==rights and u['release'].get('issue_is_not_release') is True,'release_rights_missing',uid)
                expected_waits=[{'event':j,'rule':e['rule'],'required_rights':rights,
                    'known_rights':{k:known(c.get('waits',{}).get(e['rule'],{}).get('facts',{}).get(k),c) for k in rights}}
                    for j,e in enumerate(q['events']) if j>events[n] and e['kind']=='wait' and n in e['covers']]
                require(wire_equal(u['release']['candidate_waits'],expected_waits),'release_wait_or_right_changed',uid)
            for sid,s in slots.items():
                refs=[u for u in uses.values() if u['slot']==sid]
                require(bool(refs) and set(s['binding_ids'])=={u['binding'] for u in refs},'unused_or_invented_slot',sid)
                require(s.get('fixed_address_required') is False,'hypothetical_address_is_not_fixed',sid)
                require(s.get('placement')==PLACEMENT and s.get('scope_meaning')==SCOPE_MEANING,
                        'unproved_allocation_placement',sid)
                require(set(s)=={'id','input_family','hypothetical_geometry','fixed_address_required',
                    'binding_ids','use_ids','value_ids','allocation_templates','observed_native','candidate_native',
                    'materialization','scope_loops_to_outlive','placement','scope_meaning'},'unrecognized_storage_slot_field',sid)

                originals=[index['task_uses'][u['task']][u['operand']]['observed_native'] for u in refs]
                candidate=[q['allocations'][u['binding']]['native'] for u in refs]
                require(wire_equal(s['observed_native'],originals) and wire_equal(s['candidate_native'],candidate),'native_evidence_replaced',sid)
                state='EXISTING_ALLOCATION_TEMPLATE' if all(wire_equal(s['hypothetical_geometry'],_geometry(x)) for x in originals) else 'UNMATERIALIZED_STORAGE_SLOT'
                require(s['materialization']==state,'invented_allocation_exists',sid)
                for stage in ('input','before_address','after_address'):
                    aids={u['IR_use']['sites'][stage]['allocation'] for u in refs}
                    originals=[x for x in index['stages'][stage]['allocations'] if x['id'] in aids]
                    require(len(originals)==1 and wire_equal(s['allocation_templates'][stage],originals[0]),'lexical_stage_or_template_changed',sid)
            # M2's independent cell interpreter reconstructs the original read
            # source. It does not use the producer's conservative logical_values.
            reaching={}
            for x in validation.get('value_flow',[]):
                reaching.setdefault((x['reader'],x['access']),set()).add(tuple(x['original_value']) if x['original_value'] else None)
            definitions={_uid(n,i):(n,i,a) for n,i,a in expected.values() if a['mode']==2}
            wanted_values={n+'/w'+str(i):uid for uid,(n,i,_) in definitions.items()}
            values={v['id']:v for v in request['values']}
            require(len(values)==len(request['values']) and set(values)==set(wanted_values),'value_definition_coverage')
            required_consumers={v:[] for v in wanted_values}
            for uid,(n,i,a) in expected.items():
                if a['mode']!=1:continue
                cell_sources=reaching.get((n,i),set())
                writers=[k for k in cell_sources if k and k[0]=='task']
                require(len(cell_sources)==1 and len(writers)==1,'non_unique_reaching_definition',uid)
                if len(writers)!=1:continue
                producers=[(vid,d) for vid,d in wanted_values.items() if definitions[d][0]==writers[0][1]
                           and definitions[d][2]['storage']==a['storage'] and wire_equal(definitions[d][2]['region'],a['region'])]
                require(len(producers)==1,'writer_operand_ambiguous',uid)
                if len(producers)==1:
                    vid,d=producers[0];required_consumers[vid].append(uid)
                    require(uses[uid]['slot']==uses[d]['slot'],'consumer_wrong_storage_slot',uid)
            loops_by_slot={s:[] for s in slots}
            for vid,d in wanted_values.items():
                v=values[vid];cons=required_consumers[vid];definition=uses[d]
                require(set(v)=={'id','definition','consumers','slot','logical_retention','crossed_lowered_loops'},
                        'unrecognized_storage_value_field',vid)
                require(v['definition']==d and Counter(v['consumers'])==Counter(cons),'value_consumers_missing_or_wrong',vid)
                require(v['slot']==definition['slot'],'value_slot_mismatch',vid)
                end=max([definition['event']]+[uses[x]['event'] for x in cons])
                require(v['logical_retention']=={'from_issue':definition['event'],'through_consumer_issue':end,'not_an_asynchronous_release':True},'value_retention_truncated',vid)
                crossed=[]
                for binding in definition['IR_use']['sites']['after_address']['iteration_bindings']:
                    for n,j in events.items():
                        if not definition['event']<j<end:continue
                        others=[b for a in index['task_uses'][n] for b in a['sites']['after_address']['iteration_bindings']]
                        if any(b['loop_path']==binding['loop_path'] and b['ordinal']!=binding['ordinal'] for b in others):
                            if binding['loop_path'] not in crossed:crossed.append(binding['loop_path'])
                require(wire_equal(v['crossed_lowered_loops'],crossed),'cross_iteration_scope_omitted',vid)
                for path in crossed:
                    if path not in loops_by_slot[v['slot']]:loops_by_slot[v['slot']].append(path)
            simultaneous=[]
            ordered=list(wanted_values)
            for i,a in enumerate(ordered):
                for b in ordered[i+1:]:
                    begin_a=uses[wanted_values[a]]['event'];begin_b=uses[wanted_values[b]]['event']
                    end_a=max([begin_a]+[uses[x]['event'] for x in required_consumers[a]])
                    end_b=max([begin_b]+[uses[x]['event'] for x in required_consumers[b]])
                    if max(begin_a,begin_b)<=min(end_a,end_b):simultaneous.append([a,b])
            # Co-retention is an unordered relation. Source-definition order
            # and legal candidate issue order need not enumerate a pair alike.
            pairs=request.get('simultaneous_values',[])
            require(all(isinstance(pair,(list,tuple)) and len(pair)==2 and pair[0]!=pair[1]
                        and all(v in values for v in pair) for pair in pairs), 'invalid_retention_pair')
            require(Counter(tuple(sorted(pair)) for pair in pairs)==
                    Counter(tuple(sorted(pair)) for pair in simultaneous), 'simultaneous_retention_omitted')
            for u in uses.values():
                action=('BIND_UNMATERIALIZED_SLOT' if u['differs_from_observed_geometry']
                        else 'RESOLVE_SCOPE_AND_REBIND' if loops_by_slot[u['slot']] else 'PRESERVE_ORIGINAL_USE')
                require(u.get('future_binding_action')==action,'future_binding_action_mismatch',u['id'])
            for sid,s in slots.items():
                require(Counter(s['value_ids'])==Counter(v for v in values if values[v]['slot']==sid),'slot_value_partition',sid)
                require(wire_equal(s['scope_loops_to_outlive'],loops_by_slot[sid]),'slot_scope_requirement_changed',sid)
    except (KeyError,TypeError,ValueError,IndexError,AttributeError) as exc:
        bad.append({'rule':'malformed_storage_requirement','detail':str(exc)})
    return {'status':'INVALID' if bad or validation['violations'] else 'UNKNOWN' if gaps or validation['status']=='UNKNOWN' else 'VALID_UNDER_CONTRACT',
            'structural_status':'MISMATCH' if bad else 'UNKNOWN' if gaps else 'MATCHED_REQUIREMENTS',
            'violations':bad,'obligations':gaps,'candidate_plan_status':validation['status'],
            'candidate_plan_violations':validation['violations'],'candidate_plan_obligations':validation['obligations'],
            'inputs':_inputs(p,q,c,ctx,index,source),'request_digest':digest(request),
            'applied_to_IR':False,'execution_allowed':False,'board_allowed':False,'automatic_application_allowed':False,
            'meaning':'implementation-request consistency only; not materialization, real semantics, or execution permission'}
