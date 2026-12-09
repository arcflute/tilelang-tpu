# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent relative-plan and actual-C checker; never calls the proposer."""
from copy import deepcopy
import re
from .rv_contracts import digest
from .rv_evidence import collect_evidence, admit_evidence, raw_sha
from .rv_model_contracts import repeated_wait_semantics
from .rv_loop_check import check_loop_candidate
from .rv_c_observation import inspect_c, calls
from .rv_loop_lowering import copy_loop_geometry
from .rv_plan_verify import verify_plan
from .rv_validation_boundary import check_handoff, validation_goal
from .rv_model_binding import MODEL_GUARD


def _control(b):
    args=[b[k] for k in ('program','plan','contract','context')]
    v=verify_plan(*args)
    checked=check_loop_candidate(*args,v,b['reference'],b['evidence'],b['rules'],b['candidate'])
    if checked['structure']!='MATCHED_BOUND_MODEL_LOOP_TEXT' or checked['status']=='INVALID':
        raise ValueError('invalid complete-wait control')
    return checked,v


def baseline_evidence(b):
    _control(b)
    return collect_evidence(b['program'],b['contract'],b['context'],
        code=dict(b['reference'],source=b['candidate']['candidate_source'])).as_dict()


def _rights(b):
    admitted=admit_evidence(b['program'],b['contract'],b['context'],b['relative_input_evidence'],
        dict(b['reference'],source=b['candidate']['candidate_source']))
    required=['execution_complete','source_reusable','target_reusable','configuration_reusable','device_visible']
    if admitted['violations'] or any(admitted['grants'].get('waits.all.'+x) is not True for x in required):
        raise ValueError('fresh evidence does not admit required separate rights')
    return admitted


def check_relative_plan(b, after, context, semantics):
    """Compare final states and residual obligations, not UNKNOWN verdicts."""
    result={'status':'NOT_PROVED','violations':[],'execution_allowed':False}
    try:
        p,c,q=b['program'],b['contract'],b['plan']
        checked,v0=_control(b);g=copy_loop_geometry(p);_rights(b)
        if semantics!=repeated_wait_semantics(c,context):raise ValueError('wait implementation/conditions changed')
        # Prove the deleted event independently of the producer's choice.
        events=q['events'];new=after['events'];names=[t['name'] for t in p['tasks']]
        if len(events)!=6*g['iterations']+1 or len(new)!=len(events)-1:
            raise ValueError('not one wrapper-only deletion')
        if {k:v for k,v in q.items() if k!='events'}!={k:v for k,v in after.items() if k!='events'} or new!=events[:-1]:
            raise ValueError('operation/configuration/binding or non-tail wait changed')
        for e,site in ((events[-2],'body'),(events[-1],'wrapper')):
            if e.get('kind')!='wait' or e.get('rule')!='all' or e.get('site')!=site or e.get('covers')!=names:
                raise ValueError('coverage/site/right mismatch or intervening effects')
        obs=checked['actual_observation'];text=b['candidate']['candidate_source']
        tail=text[obs['function_body_offset']+obs['body_waits'][-1]['end']:obs['wrapper_offset']-1]
        # No helper call, declaration, write, command or hidden exit code may
        # occur after the final body wait. Only the loop's closing brace remains.
        # calls().end is immediately after ')', before the required ';'.
        if re.sub(r'\s','',tail) != (';}' if g['iterations']>1 else ';'):
            raise ValueError('unreviewed work between body completion and wrapper')
        v1=verify_plan(p,after,c,context);a,z=v0.as_dict(),v1.as_dict()
        if a['status']=='INVALID' or z['status']=='INVALID':raise ValueError('invalid plan')
        final=lambda v:next(e for e in v['lifecycle_events'] if e['kind']=='final_reservations')
        left,right=final(a),final(z)
        if left!=right:raise ValueError('in-flight/completion/reuse/visibility changed')
        if any(any(t[k] is not True for k in ('done','source_free','target_free','cfg_free')) or
               'device' not in t['visible'] for t in right['tasks']):
            raise ValueError('exit still has unresolved required uses')
        for key in ('value_flow','obligations','violations','original_order_preserved','derived_serial_demand','resource_limits'):
            if digest(a[key])!=digest(z[key]):raise ValueError('changed proof obligation:'+key)
        h0,h1=a.get('host_handoff'),z.get('host_handoff')
        if not h0 or not h1:raise ValueError('missing kernel/host boundary')
        for key in ('outputs','host_status','kernel_obligations_retained','kernel_violations_retained','execution_allowed','full_chain_ready'):
            if digest(h0[key])!=digest(h1[key]):raise ValueError('host obligation changed:'+key)
        result.update(status='PROVED_RELATIVE_MODEL',same_final_reservations=True,
            same_unknown_obligations=True,same_host_obligations=True,unknowns_retained=z['obligations'],
            kernel_status=z['status'],host_status=h1['host_status'],removed_event=len(events)-1,
            waits_before=2*g['iterations']+1,waits_after=2*g['iterations'],
            scope=semantics['observables'],excluded=semantics['excluded'],
            inputs=[digest(x) for x in (b,after,context,semantics)])
    except (ValueError,KeyError,TypeError,IndexError,StopIteration) as exc:
        result['violations'].append(str(exc))
    return result


def check_wait_elision(b,plan,context,evidence,semantics,rules,candidate):
    bad=[];out={'status':'UNKNOWN','structure':'UNKNOWN','violations':bad,
        'execution_allowed':False,'full_chain_ready':False,'automatic_application_allowed':False}
    try:
        from .rv_wait_elision import elision_rules
        d=candidate.as_dict() if hasattr(candidate,'as_dict') else deepcopy(candidate)
        p,c=b['program'],b['contract'];g=copy_loop_geometry(p)
        fingerprints=[digest(x) for x in (b,plan,context,evidence,semantics,rules)]
        out.update(input_fingerprints=fingerprints,candidate_fingerprint=digest(d))
        if d.get('inputs')!=fingerprints:raise ValueError('input identity changed')
        if (d.get('kind')!='BOUND_MODEL_WAIT_ELIDED_TEXT' or d.get('parameters_bound') is not True or
                d.get('unbound') != [] or any(d.get(k) is not False for k in
                ('executable','execution_allowed','automatic_application_allowed'))):
            raise ValueError('candidate quarantine changed')
        if rules!=elision_rules(p['scope'],semantics['implementation_basis']['builds'],g['iterations']):
            raise ValueError('elision rule changed')
        source=d['candidate_source'];control=b['candidate']['candidate_source']
        identity={'reference_C':raw_sha(b['reference']['source']),'control_C':raw_sha(control),
            'candidate_C':raw_sha(source),'implementation_basis':digest(semantics),'rules':digest(rules),
            'producer':digest(b['reference']['producer'])}
        if not source.startswith(MODEL_GUARD) or d.get('candidate_sha256')!=raw_sha(source) or d.get('code_identity')!=identity or validation_goal(context)['code_identity']!=identity:
            raise ValueError('candidate code/basis identity changed')
        code=dict(b['reference'],source=source)
        admission=admit_evidence(p,c,context,evidence,code)
        if admission['violations']:raise ValueError('stale/invalid output evidence')
        for field in ('execution_complete','source_reusable','target_reusable','configuration_reusable','device_visible'):
            if admission['grants'].get('waits.all.'+field) is not True:raise ValueError('output right missing:'+field)
        v=verify_plan(p,plan,c,context);vd=v.as_dict()
        if digest(d.get('validation'))!=digest(vd):raise ValueError('stale candidate validation')
        if check_handoff(p,plan,c,context,v,d.get('host_handoff'))['status']!='BOUND_HANDOFF':
            raise ValueError('missing/stale host handoff')
        proof=check_relative_plan(b,plan,context,semantics);out['local_proof']=proof
        if proof['status']!='PROVED_RELATIVE_MODEL':raise ValueError('relative behavior not proved')
        old,_=_control(b);previous=old['actual_observation']
        structural=deepcopy(p);structural['scope']['code_id']='generated-C-sha256:'+raw_sha(source)
        obs=inspect_c(structural,code,stage_waits=True,wrapper_wait_required=False)
        out['actual_observation']=obs
        if obs['structure']!='MATCHED_SUPPORTED_C_STRUCTURE' or obs['violations'] or obs['obligations']:
            raise ValueError('unsupported or mismatched actual elided C')
        if obs['loop']!=previous['loop'] or obs['instances']!=previous['instances']:
            raise ValueError('actual loop/operand/configuration changed')
        if obs['body_waits']!=previous['body_waits'] or len(calls(source))!=len(calls(control))-1:
            raise ValueError('body wait or extra call changed')
        # Exact permitted difference, located by the independently parsed C0
        # wrapper. This is checking; the producer never performs text deletion.
        w=previous['wrapper_wait'];lo=previous['wrapper_offset']+w['offset'];hi=previous['wrapper_offset']+w['end']
        if control[hi:hi+2]!=';\n' or source!=control[:lo]+control[hi+2:]:
            raise ValueError('difference is not precisely the proved wrapper call')
        # Reconstruct all dynamic body events from actual positions, not the
        # producer's native event table or its deleted-count summary.
        trace=[];issued=[]
        for i in range(g['iterations']):
            tokens=[]
            for t in p['tasks']:
                if (t['iteration'][0][1] if t['iteration'] else 0)!=i:continue
                x=obs['instances'][t['name']];start=x['span_in_function'][0]
                tokens.extend([(start,{'kind':'configure','task':t['name']}),
                               (start+x['call']['offset'],{'kind':'issue','task':t['name']})])
            tokens += [(w['offset'],{'kind':'wait','rule':'all','site':'body'}) for w in obs['body_waits']]
            for _,e in sorted(tokens,key=lambda x:x[0]):
                if e['kind']=='issue':issued.append(e['task'])
                if e['kind']=='wait':e['covers']=list(issued)
                trace.append(e)
        keys=('kind','task','rule','covers','site')
        if trace!=[{k:e[k] for k in keys if k in e} for e in plan['events']]:
            raise ValueError('actual dynamic event/wait coverage differs from plan')
        native=d['native_events'];nw=[x for x in native if x['kind']=='candidate_wait']
        if len(nw)!=2 or [x['plan_index'] for x in nw]!=['2','5']:
            raise ValueError('native event wait mapping changed')
        if any(x['rule']!=rules['version'] or x['tag']!='3735928559' or x['engine']!='0' or
               x.get('binding')!='MODEL_ONLY' for x in nw):
            raise ValueError('native wait parameters changed')
        keep=lambda es:[e for e in es if e['kind']!='candidate_wait']
        if keep(native)!=keep(b['candidate']['native_events']):raise ValueError('native operation/configuration observations changed')
        out.update(structure='MATCHED_WAIT_ELIDED_MODEL_TEXT',kernel_validation=vd['status'],
            evidence_admission=admission,recovered_events=trace,host_handoff=d['host_handoff'])
    except (ValueError,KeyError,TypeError,IndexError) as exc:
        bad.append(str(exc))
    if bad:out.update(status='INVALID',structure='MISMATCH')
    return out
