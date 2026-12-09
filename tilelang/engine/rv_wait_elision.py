# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""One relative model transformation: remove an already-covered wrapper wait.

This producer consumes public events. It does not edit C or grant execution.
M8's complete-wait plan/text is retained as the control and failure fallback.
"""
from copy import deepcopy
import json
from .rv_contracts import digest, known
from .rv_evidence import collect_evidence, admit_evidence, raw_sha
from .rv_loop_lowering import copy_loop_geometry, loop_plan, loop_rules, preview_loop_safely
from .rv_model_contracts import repeated_wait_semantics
from .rv_model_binding import MODEL_GUARD
from .rv_serial_lowering import QuarantinedRVCandidate
from .rv_validation_boundary import kernel_context
from .rv_plan_verify import verify_plan

RULE = 'rvt-model-loop-tail-elision-v1'


def elision_rules(scope, builds, n):
    r=loop_rules(scope,builds,n)
    r.update(version=RULE,parameters=r['parameters'][:-1],
             removed_site='wrapper_only',relative_to='rvt-model-loop-copy-v1')
    return r


def propose_tail_elision(program, plan, contract, context, semantics):
    """Conservative event producer; independent proof is required afterwards."""
    copy_loop_geometry(program)
    if semantics!=repeated_wait_semantics(contract,context):
        raise ValueError('wait has unknown/changed independent effects')
    if plan!=loop_plan(program): raise ValueError('not the original complete-wait serial plan')
    a,b=plan['events'][-2:]
    if (a['kind']!='wait' or a['site']!='body' or b['site']!='wrapper' or
            a['rule']!=b['rule'] or a['covers']!=b['covers']):
        raise ValueError('no consecutive equivalent global waits')
    for field in ('execution_complete','source_reusable','target_reusable','configuration_reusable'):
        if known(contract['waits'][a['rule']]['facts'][field],contract) is not True:
            raise ValueError('missing wait right:'+field)
    result=deepcopy(plan);result['events'].pop()
    return result


def lower_wait_elision(baseline, emit):
    from .rv_wait_elision_check import check_relative_plan, check_wait_elision, baseline_evidence
    p,c=baseline['program'],baseline['contract']
    ctx0=baseline['context'];q0=baseline['plan'];g=copy_loop_geometry(p)
    semantics=repeated_wait_semantics(c,ctx0)
    fresh_input=baseline_evidence(baseline)
    baseline=deepcopy(baseline);baseline['relative_input_evidence']=fresh_input
    q=propose_tail_elision(p,q0,c,ctx0,semantics)
    # Prove the public event change BEFORE invoking native generation.
    before=check_relative_plan(baseline,q,ctx0,semantics)
    if before['status']!='PROVED_RELATIVE_MODEL':raise ValueError(str(before))
    rules=elision_rules(p['scope'],semantics['implementation_basis']['builds'],g['iterations'])
    native=[]
    for index,e in enumerate(q['events']):
        row={'kind':e['kind']}
        if e['kind']=='wait':row.update(rule=RULE,**rules['parameters'][index//3])
        else:
            t=p['tasks'][index//3]
            row.update(task=t['name'],origin=t['origin'],iteration=str(index//6))
        native.append(row)
    emitted=emit(native);source=str(emitted['source'])
    if not source.startswith(MODEL_GUARD):raise ValueError('candidate quarantine missing')
    # No evidence-bundle/proof hash inside its own context. Basis, output code
    # and resulting evidence/certificate are successive, acyclic identities.
    identity={'reference_C':raw_sha(baseline['reference']['source']),
        'control_C':baseline['candidate']['candidate_sha256'],'candidate_C':raw_sha(source),
        'implementation_basis':digest(semantics),'rules':digest(rules),
        'producer':digest(baseline['reference']['producer'])}
    ctx=kernel_context(ctx0,code_identity=identity,serial_original_storage=True)
    actual_code=dict(baseline['reference'],source=source)
    evidence=collect_evidence(p,c,ctx,code=actual_code).as_dict()
    admission=admit_evidence(p,c,ctx,evidence,actual_code)
    if admission['violations']:raise ValueError('fresh output evidence rejected')
    v=verify_plan(p,q,c,ctx)
    data={'schema':1,'kind':'BOUND_MODEL_WAIT_ELIDED_TEXT','candidate_source':source,
        'candidate_sha256':raw_sha(source),'parameters_bound':True,'executable':False,
        'execution_allowed':False,'automatic_application_allowed':False,'unbound':[],
        'inputs':[digest(x) for x in (baseline,q,ctx,evidence,semantics,rules)],
        'code_identity':identity,'validation':v.as_dict(),'host_handoff':v.as_dict().get('host_handoff'),
        'native_events':[{str(k):str(v) for k,v in e.items()} for e in emitted['events']]}
    candidate=QuarantinedRVCandidate(json.dumps(data,sort_keys=True))
    checked=check_wait_elision(baseline,q,ctx,evidence,semantics,rules,candidate)
    if checked['structure']!='MATCHED_WAIT_ELIDED_MODEL_TEXT' or checked['local_proof']['status']!='PROVED_RELATIVE_MODEL':
        raise ValueError(str(checked))
    return {'status':'BOUND_MODEL_WAIT_ELIDED_TEXT','baseline':baseline,'program':p,'contract':c,
        'plan':q,'context':ctx,'evidence':evidence,'evidence_admission':admission,
        'semantics':semantics,'rules':rules,'candidate':candidate.as_dict(),'check':checked,
        'execution_allowed':False,'hardware_allowed':False,'original_C_fallback':True,
        'control_candidate_fallback':True}


def preview_wait_elision_safely(analysis,source,original,addressed,target,source_identity,builds):
    baseline=preview_loop_safely(analysis,source,original,addressed,target,source_identity,builds)
    try:
        if baseline['status']!='BOUND_MODEL_LOOP_TEXT':raise ValueError('complete-wait control unavailable')
        import tvm
        emit=tvm._ffi.get_global_func('target.describe.tilelang_rv_model_wait_elided_text')
        return lower_wait_elision(baseline,lambda events:emit(addressed,target,events))
    except Exception as exc:
        return {'status':'wait_elision_refused','diagnostics':[type(exc).__name__+': '+str(exc)],
                'baseline':baseline,'execution_allowed':False,'original_C_fallback':True,
                'control_candidate_fallback':True}
