# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Finite original-order Copy loop lowering through native IR codegen.

Plans contain every iteration instance. The emitter preserves the actual loop,
emits both body waits and a separate wrapper drain; no C string repetition.
The old single-tile rules and ordinary kernel_source remain unchanged.
"""
from copy import deepcopy
import json
from .rv_contracts import digest
from .rv_lifecycle import original_plan
from .rv_plan_verify import verify_plan
from .rv_evidence import collect_evidence, raw_sha
from .rv_serial_lowering import QuarantinedRVCandidate, check_ir_scope
from .rv_model_binding import model_inputs, bound_rules, MODEL_GUARD
from .rv_validation_boundary import kernel_context

LOOP_RULE = 'rvt-model-loop-copy-v1'


def copy_loop_geometry(program):
    """Validate finite rectangular operands, coordinates and original storage."""
    tasks = program['tasks']
    if len(tasks) % 2 or not 2 <= len(tasks) <= 16:
        raise ValueError('one to eight load/store iterations required')
    n = len(tasks) // 2
    first = tasks[0]; local = first['accesses'][1]
    rows, width = [b-a for a,b in local['region']]
    if type(rows) is not int or type(width) is not int or rows <= 0 or width <= 0:
        raise ValueError('positive complete static tile required')
    origins = [t['origin'] for t in tasks[:2]]
    if len(set(origins)) != 2: raise ValueError('two unique semantic Copy origins required')
    global_ids = [tasks[0]['accesses'][0]['storage'], tasks[1]['accesses'][1]['storage']]
    if global_ids[0] == global_ids[1]: raise ValueError('input/output alias')
    local_ids = []
    dims = ('address','bytes_per_lane','lanes','alignment','bank_bytes','bank_count','layout','padding')
    geometry = {k: local['native'][k] for k in dims}
    for j,t in enumerate(tasks):
        i, phase = divmod(j,2)
        if (t['operation'] != 'tl.tpu.copy' or t['unknown'] or not t['states'] or
                t['origin'] != origins[phase] or t['source'].get('execution_condition') != 'finite_unconditional'):
            raise ValueError('unconditional original-order Copy subset only')
        iteration = t['iteration']
        if iteration != first['iteration'][:0] and (len(iteration)!=1 or iteration[0][1]!=i or
                iteration[0][0]!=first['iteration'][0][0]):
            raise ValueError('iteration binding mismatch')
        if n > 1 and len(iteration) != 1: raise ValueError('loop instance required')
        if [a['mode'] for a in t['accesses']] != [1,2]: raise ValueError('Copy read/write order')
        spaces = ['GMEM','LMEM'] if phase == 0 else ['LMEM','GMEM']
        if [a['space'] for a in t['accesses']] != spaces: raise ValueError('load/store order')
        if len(t['source']['operand_origins']) != 2: raise ValueError('missing IR operands')
        for a,m in zip(t['accesses'],t['source']['operand_origins']):
            if a['may_alias'] or m['dtype'] != 'float16': raise ValueError('noalias FP16 required')
            region = [[0,rows],[0,width]] if a['space']=='LMEM' else [[0,rows],[i*width,(i+1)*width]]
            shape = [rows,width] if a['space']=='LMEM' else [rows,n*width]
            if digest(a['region']) != digest(region) or m['logical_shape'] != shape:
                raise ValueError('incomplete tile, boundary, offset or full tensor shape mismatch')
            if a['space']=='LMEM':
                if {k:a['native'][k] for k in dims} != geometry: raise ValueError('native storage geometry changed')
            elif a['storage'] != global_ids[phase]: raise ValueError('global identity changed')
        if phase == 0: local_ids.append(t['accesses'][1]['storage'])
        elif t['accesses'][0] != dict(tasks[j-1]['accesses'][1],mode=1):
            raise ValueError('load/store local binding mismatch')
    if set(program['objects']) != set(global_ids+local_ids): raise ValueError('extra object or scratch')
    return {'iterations':n,'rows':rows,'tile_width':width,'origins':origins,
            'global_objects':global_ids,'local_instances':local_ids,'native_geometry':geometry}


def loop_plan(program):
    copy_loop_geometry(program)
    q = original_plan(program); events=[];issued=[]
    for t in program['tasks']:
        issued.append(t['name'])
        events += [{'kind':'configure','task':t['name']}, {'kind':'issue','task':t['name']},
                   {'kind':'wait','rule':'all','covers':list(issued),'site':'body',
                    'reasons':['consumer/configuration/next-iteration storage reuse']}]
    events.append({'kind':'wait','rule':'all','covers':list(issued),'site':'wrapper','reasons':['final drain']})
    q['events']=events
    return q


def loop_rules(scope, builds, n):
    if type(n) is not int or not 1 <= n <= 8: raise ValueError('finite loop bound')
    r=bound_rules(scope,builds)
    r.update(version=LOOP_RULE,iterations=n,
             parameters=[{'tag':'3735928559','engine':'0'} for _ in range(2*n+1)])
    r['model_conditions']=[x.replace('one single-core Copy invocation','one single-core finite Copy invocation')
                           for x in r['model_conditions']]
    return r


def lower_loop(program,plan,contract,context,validation,reference,evidence,rules,emit):
    g=copy_loop_geometry(program)
    fresh=verify_plan(program,plan,contract,context)
    if (not validation.is_current(program,plan,contract,context) or
            digest(fresh.as_dict())!=digest(validation.as_dict()) or fresh.as_dict()['status']=='INVALID'):
        raise ValueError('stale/invalid loop plan')
    if digest(plan)!=digest(loop_plan(program)): raise ValueError('only unchanged serial loop plan')
    if rules!=loop_rules(program['scope'],rules['builds'],g['iterations']): raise ValueError('loop rule mismatch')
    native=[]
    for i,e in enumerate(plan['events']):
        row={'kind':e['kind']}
        if e['kind']=='wait':
            row.update(rule=LOOP_RULE,**rules['parameters'][i//3])
        else:
            t=program['tasks'][i//3]
            row.update(task=t['name'],origin=t['origin'],iteration=str(i//6))
        native.append(row)
    emitted=emit(native);text=str(emitted['source'])
    if not text.startswith(MODEL_GUARD): raise ValueError('missing bound-text quarantine')
    identity={'reference_C':raw_sha(reference['source']),'candidate_C':raw_sha(text),
              'rules':digest(rules),'evidence':digest(evidence),'producer':digest(reference['producer'])}
    ctx=kernel_context(context,code_identity=identity,serial_original_storage=True)
    v=verify_plan(program,plan,contract,ctx)
    d={'schema':1,'kind':'BOUND_MODEL_LOOP_TEXT','candidate_source':text,'candidate_sha256':raw_sha(text),
       'parameters_bound':True,'executable':False,'execution_allowed':False,'automatic_application_allowed':False,
       'inputs':[digest(x) for x in (program,plan,contract,ctx,reference,evidence,rules)],
       'code_identity':identity,'validation':v.as_dict(),'host_handoff':v.as_dict().get('host_handoff'),
       'native_events':[{str(k):str(v) for k,v in e.items()} for e in emitted['events']],
       'unbound':[],'iteration_mapping':g}
    return QuarantinedRVCandidate(json.dumps(d,sort_keys=True)),ctx,v


def preview_loop_safely(analysis,source,original,addressed,target,source_identity,builds):
    try:
        import tvm
        from .rv_model_contracts import CONDITIONS, model_copy_contract
        from .rv_loop_check import check_loop_candidate, check_reference
        check_ir_scope(original,addressed,max_iterations=8)
        p,_,ctx=model_inputs(analysis['lifecycle'],analysis['verification_context'],builds)
        ctx['model_execution_conditions']=dict(CONDITIONS)
        c=model_copy_contract(p,ctx,builds);g=copy_loop_geometry(p);q=loop_plan(p)
        ref={'source':source,'events':analysis['emission_events'],'format':'rv-copy-add-C-v1',
             'producer':{'identity':deepcopy(source_identity),'addressed_IR':digest(addressed.script()),
                         'input_IR':digest(original.script()),'original_scope':deepcopy(analysis['lifecycle']['scope'])}}
        ev=collect_evidence(p,c,ctx,code=ref).as_dict();rules=loop_rules(p['scope'],builds,g['iterations'])
        ctx=kernel_context(ctx,code_identity={'reference_C':raw_sha(source)},serial_original_storage=True)
        v=verify_plan(p,q,c,ctx)
        emit=tvm._ffi.get_global_func('target.describe.tilelang_rv_model_loop_text')
        d,ctx,v=lower_loop(p,q,c,ctx,v,ref,ev,rules,lambda e:emit(addressed,target,e))
        checked=check_loop_candidate(p,q,c,ctx,v,ref,ev,rules,d)
        return {'status':'BOUND_MODEL_LOOP_TEXT','program':p,'plan':q,'contract':c,'context':ctx,
                'reference':ref,'evidence':ev,'rules':rules,'candidate':d.as_dict(),'check':checked,
                'reference_check':check_reference(p,ref), 'compiler_only':True,
                'execution_allowed':False,'hardware_allowed':False,'original_C_fallback':True}
    except Exception as exc:
        return {'status':'lowering_not_available','execution_allowed':False,'original_C_fallback':True,
                'diagnostics':[type(exc).__name__+': '+str(exc)]}
