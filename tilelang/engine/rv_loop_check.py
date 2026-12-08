# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent finite C-loop inspection. No native lowering decisions reused.

Recover dynamic issue/configuration/wait order from actual C positions and loop
bounds, then compare to the public events and IR operands. Reuse basic finite
C geometry, not a producer's claimed trace. This never authorizes execution.
"""
from copy import deepcopy
from .rv_contracts import digest
from .rv_evidence import raw_sha
from .rv_c_observation import inspect_c, calls, UnsupportedC
from .rv_lowering_check import _without_wait_lines
from .rv_plan_verify import verify_plan
from .rv_validation_boundary import check_handoff, validation_goal
from .rv_model_binding import MODEL_GUARD


def check_reference(program, reference):
    observation=inspect_c(program,reference)
    bad=list(observation['violations']);gaps=list(observation['obligations'])
    producer=reference.get('producer',{})
    if not all(producer.get(k) for k in ('identity','addressed_IR','input_IR','original_scope')):
        bad.append('normal_compilation_provenance_missing')
    if producer.get('original_scope',{}).get('code_id') != program['scope']['code_id']:
        bad.append('reference_source_scope_mismatch')
    if observation.get('wrapper_wait',{}).get('args')!=['0xdeadbeef','0']:
        bad.append('normal_reference_wrapper_changed')
    if observation.get('body_waits'): bad.append('candidate_disguised_as_normal_reference')
    return {'status':'INVALID' if bad else 'UNKNOWN' if gaps else 'STRUCTURE_CHECKED',
            'structure':'MATCHED_NORMAL_REFERENCE' if not bad and not gaps else 'UNVERIFIED',
            'violations':bad,'obligations':gaps,'observation':observation,
            'identities':[digest(program),digest(reference)],'execution_allowed':False}


def check_loop_candidate(program,plan,contract,context,validation,reference,evidence,rules,candidate):
    bad=[];gaps=[]
    out={'status':'UNKNOWN','structure':'UNKNOWN','violations':bad,'obligations':gaps,
         'execution_allowed':False,'automatic_application_allowed':False,'full_chain_ready':False}
    try:
        from .rv_loop_lowering import loop_rules, copy_loop_geometry
        d=candidate.as_dict() if hasattr(candidate,'as_dict') else deepcopy(candidate)
        fingerprints=[digest(x) for x in (program,plan,contract,context,reference,evidence,rules)]
        out.update(input_fingerprints=fingerprints,candidate_fingerprint=digest(d))
        v=verify_plan(program,plan,contract,context);vd=v.as_dict()
        out['kernel_validation']=vd['status']
        if not validation.is_current(program,plan,contract,context) or digest(validation.as_dict())!=digest(vd):
            bad.append('stale_plan_validation')
        if vd['status']=='INVALID': bad.append('invalid_loop_plan')
        if d.get('inputs')!=fingerprints or digest(d.get('validation'))!=digest(vd): bad.append('input_or_validation_changed')
        if d.get('kind')!='BOUND_MODEL_LOOP_TEXT' or d.get('parameters_bound') is not True or any(
                d.get(k) is not False for k in ('executable','execution_allowed','automatic_application_allowed')):
            bad.append('loop_quarantine_changed')
        geometry=copy_loop_geometry(program);n=geometry['iterations']
        if d.get('iteration_mapping')!=geometry: bad.append('iteration_mapping_changed')
        if digest(rules)!=digest(loop_rules(program['scope'],rules['builds'],n)): bad.append('loop_rule_changed')
        source=d['candidate_source'];identity={'reference_C':raw_sha(reference['source']),
            'candidate_C':raw_sha(source),'rules':digest(rules),'evidence':digest(evidence),'producer':digest(reference['producer'])}
        if not source.startswith(MODEL_GUARD): bad.append('private_build_guard_missing')
        if d.get('candidate_sha256')!=raw_sha(source) or d.get('code_identity')!=identity or validation_goal(context)['code_identity']!=identity:
            bad.append('code_or_rule_identity_changed')
        if check_handoff(program,plan,contract,context,v,d.get('host_handoff'))['status']!='BOUND_HANDOFF':
            bad.append('host_handoff_missing_or_changed')
        out['host_handoff']=d.get('host_handoff')
        ref=check_reference(program,reference);out['reference_observation']=ref
        if ref['structure']!='MATCHED_NORMAL_REFERENCE': bad.append('reference_not_independently_matched')
        structural=deepcopy(program);structural['scope']['code_id']='generated-C-sha256:'+raw_sha(source)
        obs=inspect_c(structural,dict(reference,source=source),stage_waits=True)
        out['actual_observation']=obs;bad.extend(obs['violations']);gaps.extend(obs['obligations'])
        if obs['structure']!='MATCHED_SUPPORTED_C_STRUCTURE':
            raise UnsupportedC('actual loop C not completely observed')
        loop=obs['loop']
        if (n>1 and (loop is None or loop['minimum']!=0 or loop['extent']!=n)) or (n==1 and loop is not None):
            bad.append('actual_loop_extent_mismatch')
        waits=[w for w in calls(source) if w['name']=='rvt_sync_i']
        if len(waits)!=3 or len(obs['body_waits'])!=2: bad.append('body_wait_or_wrapper_drain_count')
        if any(w['args']!=['3735928559','0'] for w in waits): bad.append('actual_wait_parameters')
        # Recover a dynamic trace: C positions establish configure/issue order;
        # the actual serial loop repeats that body. Never use emitted counts.
        trace=[];issued=[]
        for iteration in range(n):
            tokens=[]
            for t in program['tasks']:
                ordinal=t['iteration'][0][1] if t['iteration'] else 0
                if ordinal!=iteration: continue
                x=obs['instances'][t['name']];lo=x['span_in_function'][0]
                tokens += [(lo,{'kind':'configure','task':t['name']}),
                           (lo+x['call']['offset'],{'kind':'issue','task':t['name']})]
            for w in obs['body_waits']:
                if loop and not loop['body_start']<w['offset']<loop['body_end']:
                    bad.append('wait_outside_iteration')
                tokens.append((w['offset'],{'kind':'wait','rule':'all','site':'body'}))
            for _,event in sorted(tokens,key=lambda x:x[0]):
                if event['kind']=='issue':issued.append(event['task'])
                if event['kind']=='wait':event['covers']=list(issued)
                trace.append(event)
        trace.append({'kind':'wait','rule':'all','covers':list(issued),'site':'wrapper'})
        out['recovered_events']=trace
        keys=('kind','task','rule','covers','site')
        projected=lambda events:[{k:e[k] for k in keys if k in e} for e in events]
        if projected(plan['events'])!=trace: bad.append('actual_C_event_or_wait_coverage_mismatch')
        names=[t['name'] for t in program['tasks']]
        if issued!=names or len(set(issued))!=len(names): bad.append('iteration_issue_missing_duplicate_or_order')
        # Independent original-binding checks, including lexical-instance IDs.
        if set(plan['allocations'])!={k+'/v0' for k in program['objects']}:bad.append('allocation_set_changed')
        for aid,a in plan['allocations'].items():
            if a['version']!=0 or aid!=a['object']+'/v0' or a['native']!=program['objects'][a['object']]['native']:
                bad.append('native_allocation_or_version_changed')
        for t in program['tasks']:
            if plan['bindings'][t['name']] != [a['storage']+'/v0' for a in t['accesses']]:bad.append('operand_binding_changed')
        if _without_wait_lines(source[len(MODEL_GUARD):])!=_without_wait_lines(reference['source']):
            bad.append('unaccounted_C_ABI_preprocessor_or_address_change')
        native=d['native_events']
        keep=lambda events:[e for e in events if e['kind'] not in ('candidate_wait','lifecycle')]
        if digest(keep(native))!=digest(keep(reference['events'])):bad.append('configuration_or_allocation_sidecar_changed')
        nw=[e for e in native if e['kind']=='candidate_wait']
        if len(nw)!=3 or [e['plan_index'] for e in nw]!=['2','5',str(6*n)]:bad.append('native_wait_instance_mapping')
        for e in nw:
            if any(e.get(k)!=v for k,v in {'rule':rules['version'],'tag':'3735928559','engine':'0','binding':'MODEL_ONLY'}.items()):
                bad.append('native_wait_rule_changed')
        out['structure']='MISMATCH' if bad else 'UNKNOWN' if gaps else 'MATCHED_BOUND_MODEL_LOOP_TEXT'
        out['complete_compilable_C']=not bad and not gaps
        gaps += ['host visibility needs an independently completed model event/readback chain',
                 'unknown SDK effects and real hardware semantics are not erased by waits']
    except (ValueError,KeyError,TypeError,IndexError) as exc:
        gaps.append('unsupported_loop_inspection:'+str(exc))
    out['status']='INVALID' if bad else 'UNKNOWN'
    if bad:out['structure']='MISMATCH'
    return out
