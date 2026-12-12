# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Finite public events through actual Shadow IR, allocator and native text.

Run only through rv_offline (compiler libraries, never an SDK runtime).
Fixtures retain the Copy/two-live-local programs from the body-wait tests.
"""
from rv_offline import setup
T, tvm, lower, WORK, IDENTITY = setup()
from copy import deepcopy
import json
import os
from unittest.mock import patch
from tilelang.engine import rv_backend_mapping as B, rv_async_proposals as A
from tilelang.engine.rv_contracts import digest
from tilelang.engine.rv_model_binding import REVIEWED_BUILDS
from tilelang.engine.rv_c_observation import inspect_c
from tilelang.engine.rv_evidence import raw_sha


def make(n):
    @T.prim_func
    def example(A:T.Tensor((4,32*n),'float16'),B:T.Tensor((4,32*n),'float16'),C:T.Tensor((4,32*n),'float16')):
        with T.Kernel(1,is_cpu=True):
            x=T.alloc_shared((4,32),'float16')
            for i in T.serial(n):
                T.ppl_copy(A[0,i*32],x)
                T.ppl_copy(x,C[0,i*32])
    return example.with_attr('tir.noalias',True)


def separate():
    @T.prim_func
    def example(A:T.Tensor((4,64),'float16'),B:T.Tensor((4,64),'float16'),C:T.Tensor((4,64),'float16')):
        with T.Kernel(1,is_cpu=True):
            x=T.alloc_shared((4,32),'float16');y=T.alloc_shared((4,32),'float16')
            T.ppl_copy(A[0,0],x);T.ppl_copy(A[0,32],y)
            T.ppl_copy(x,C[0,0]);T.ppl_copy(y,C[0,32])
    return example.with_attr('tir.noalias',True)


compiles = []
def compile_(f, **kw):
    compiles.append({k: (digest(v) if k in ("rv_shadow_storage","rv_shadow_schedule") else deepcopy(v)) for k,v in kw.items()})
    artifact=lower(f,target='tpu -mcpu=bm1690e -tpu-programming-model=rv',runtime_only=True,runtime_mode='cmodel',
        rv_mapping_source_identity={k:IDENTITY[k] for k in ('compiler_library','compiler_sha256','tvm_library','tvm_sha256')},**kw)
    compiles[-1]['result_shadow_counts']=deepcopy((artifact.rv_analysis or {}).get('shadow_schedule',{}).get('counts'))
    save(WORK/'CALLS.json',compiles)
    return artifact


def save(path, x): path.write_text(json.dumps(x,indent=2)+'\n')


def changed(before, after, path=''):
    if digest(before)==digest(after): return []
    if isinstance(before,dict) and isinstance(after,dict):
        return [row for k in sorted(set(before)|set(after)) for row in
                changed(before.get(k),after.get(k),path+'/'+k)]
    if isinstance(before,list) and isinstance(after,list) and len(before)==len(after):
        return [row for i,(x,y) in enumerate(zip(before,after)) for row in changed(x,y,path+'/'+str(i))]
    return [{'path':path,'before':before,'after':after}]



def fanout():
    @T.prim_func
    def example(A:T.Tensor((4,64),'float16'),B:T.Tensor((4,64),'float16'),C:T.Tensor((4,64),'float16')):
        with T.Kernel(1,is_cpu=True):
            x=T.alloc_shared((4,32),'float16')
            T.ppl_copy(A[0,0],x)
            T.ppl_copy(x,C[0,0]);T.ppl_copy(x,C[0,32])
    return example.with_attr('tir.noalias',True)


def overwrite():
    @T.prim_func
    def example(A:T.Tensor((4,64),'float16'),B:T.Tensor((4,64),'float16'),C:T.Tensor((4,64),'float16')):
        with T.Kernel(1,is_cpu=True):
            x=T.alloc_shared((4,32),'float16')
            T.ppl_copy(A[0,0],x);T.ppl_copy(A[0,32],x)
            T.ppl_copy(x,C[0,0])
    return example.with_attr('tir.noalias',True)


from tilelang.engine import tpu_rv_effects as E
from tilelang.engine import rv_storage_requirements as S

from tilelang.engine import rv_shadow_schedule as P, rv_shadow_schedule_check as V
from tilelang.engine import rv_shadow_check as SV
options={'rv_taskgraph':'explain','rv_plan_preview':'async_bounded','rv_mapping_preview':'describe'}
cases=[];bundles={}
fixtures=[('copy_n2',make(2)),('copy_n5',make(5)),('two_live_local',separate()),
          ('fanout',fanout()),('overwrite',overwrite()),('copy_n1',make(1)),('copy_n8',make(8))]
for label,f in fixtures:
    folder=WORK/label;folder.mkdir();captured=[]; original_index=E.allocation_use_index
    def capture(original,before,after,p):
        captured.append((original,before,after)); return original_index(original,before,after,p)
    with patch.object(E,'allocation_use_index',side_effect=capture):original=compile_(f,**options)
    g=original.rv_analysis
    for stage,module in zip(('input','before_address','after_address'),captured[0]):
        (folder/(stage+'.ir.json')).write_text(tvm.ir.save_json(module));(folder/(stage+'.tir')).write_text(module.script())
    (folder/'R.c').write_text(original.kernel_source);save(folder/'original_analysis.json',g)
    p=g['lifecycle'];sp,sc,sctx=A.async_synthetic_projection(p,capacity=262144,budget=1024,outstanding=2,
        wait_coverage='all_prior_tasks',capture_at_issue=True)
    preview=A.propose_async_plans(sp,sc,sctx)
    mapping=B.describe_candidates(sp,sc,sctx,preview,real_origin={'program':p,'code':g['mapping_preview']['code_observation']},
                                  ir_index=g['allocation_use_index'])
    spec={'program':sp,'plan':preview['candidates'][1]['plan'],'contract':sc,'context':sctx,
          'requirements':mapping['candidates'][1]['storage_requirements']}
    save(folder/'request_source.json',{'spec':spec,'preview':preview,'mapping':mapping,
        'changed_fields':changed({'program':p,'contract':g['capability_contract'],'context':g['verification_context']},
                                {'program':sp,'contract':sc,'context':sctx})})
    result=compile_(f,**options,rv_shadow_schedule=spec);out=result.rv_analysis['shadow_schedule']
    save(folder/'schedule_result.json',out)
    for key in ('schedule_before_address','schedule_after_address'):
        if key in out:
            (folder/(key+'.ir.json')).write_text(out[key]);(folder/(key+'.tir')).write_text(tvm.ir.load_json(out[key]).script())
    if 'schedule_source' in out:(folder/'schedule.c').write_text(out['schedule_source'])
    print(label,out['status'],out['diagnostics'],out['counts'],flush=True)
    assert out['status']=='SHADOW_SCHEDULE_OBSERVED',out['diagnostics']
    assert out['reference_facts']['IR_digest']==out['storage_reference']['shadow_facts']['IR_digest']
    assert result.kernel_source==original.kernel_source
    assert {k:v for k,v in result.rv_analysis.items() if k!='shadow_schedule'}==g
    assert not out['production_schedule_applied'] and not out['execution_allowed'] and out['H']==0
    from rv_completion_oracle import enumerate_full_tiles
    enumerated=enumerate_full_tiles(sp,out['rebound_plan'],out['allocated_facts'],out['native_problem'],
        out['actual_addresses'],out['storage_reference']['storage_check']['slot_to_owner'],out['allocation_limits'],capture=True,credit=2)
    save(folder/'completion_oracle.json',enumerated)
    assert enumerated['status'] in ('SAFE_IN_ENUMERATED_MODEL','BOUNDED'),enumerated
    if label=='copy_n2':assert enumerated['status']=='SAFE_IN_ENUMERATED_MODEL'
    cases.append({'case':label,'oracle':{k:enumerated.get(k) for k in ('status','states','limit')},'counts':out['counts'],'addresses':out['actual_addresses'],
                  'issue_order':out['allocated_facts']['source_tasks'],'waits':out['abstract_waits'],
                  'markers':out['text_wait_markers'],'wrapper_calls':out['wrapper_SDK_calls']})
    bundles[label]=(f,original,captured[0],spec,result)
save(WORK/'RESULTS.json',cases);save(WORK/'IDENTITY.json',IDENTITY)

# A legal manual variant is separate from the automatic-strategy count.
f,original,modules,spec,result=bundles['copy_n2'];g=original.rv_analysis
variant=deepcopy(spec);events=variant['plan']['events'];events[:4]=events[2:4]+events[:2]
variant['requirements']=S.describe_storage_requirements(variant['program'],variant['plan'],variant['contract'],
    variant['context'],g['allocation_use_index'],g['lifecycle'])
variant_check=V.check_events(*(variant[k] for k in ('program','plan','contract','context')))
assert variant_check['status']=='VALID_UNDER_CONTRACT'
manual=compile_(f,**options,rv_shadow_schedule=variant);vout=manual.rv_analysis['shadow_schedule']
save(WORK/'manual_variant_spec.json',variant);save(WORK/'manual_variant_result.json',vout)
assert vout['status']=='SHADOW_SCHEDULE_OBSERVED',vout['diagnostics']
assert vout['allocated_facts']['source_tasks']!=result.rv_analysis['shadow_schedule']['allocated_facts']['source_tasks']
assert vout['schedule_source']!=result.rv_analysis['shadow_schedule']['schedule_source']
assert manual.kernel_source==original.kernel_source

out=result.rv_analysis['shadow_schedule'];p,q,c,ctx=(spec[k] for k in ('program','plan','contract','context'))
negative=[];mutations=WORK/'mutations';mutations.mkdir()
def record(name,check,expected='INVALID'):
    negative.append({'name':name,'expected':expected,'result':check});save(WORK/'NEGATIVES.json',negative)
    assert check['status']==expected,(name,check['status'],check.get('violations'))

# Independent plan semantics; these are not just fingerprint mismatches.
for label,change in [
    ('wait_missing_prior',lambda x:x['events'][4]['covers'].pop()),
    ('wait_future',lambda x:x['events'][4]['covers'].append(q['events'][5]['task'])),
    ('wait_duplicate',lambda x:x['events'][4]['covers'].append(x['events'][4]['covers'][0])),
    ('wait_wrong_boundary',lambda x:x['events'].insert(2,x['events'].pop(4))),
    ('final_drain_missing_wrapper_cannot_replace',lambda x:x['events'].pop()),
    ('configure_issue_separated',lambda x:x['events'].__setitem__(slice(0,3),[x['events'][0],x['events'][2],x['events'][1]])),
    ('duplicate_task',lambda x:x['events'].__setitem__(slice(2,4),deepcopy(x['events'][:2]))),
    ('unknown_event',lambda x:x['events'].__setitem__(0,{'kind':'magic','task':x['events'][0]['task']})),
    ('missing_task',lambda x:x['events'].__delitem__(slice(2,4))),
    ('store_relative_order',lambda x:x['events'].__setitem__(slice(5,9),x['events'][7:9]+x['events'][5:7])),
    ('store_before_load_completion',lambda x:x['events'].pop(4)),
]:
    bad=deepcopy(q);change(bad);record(label,V.check_events(p,bad,c,ctx))

controls=[]
for value in (True,False,None):
    cc=deepcopy(c);cc['facts']['configuration_capture_at_issue']['value']=value
    if value is None:cc['facts']['configuration_capture_at_issue']['status']='UNKNOWN'
    checked=V.check_events(p,q,cc,ctx);controls.append({'capture':value,'result':checked})
    record('capture_'+str(value),checked,'VALID_UNDER_CONTRACT' if value is True else 'INVALID' if value is False else 'UNKNOWN')
cc=deepcopy(c);cx=deepcopy(ctx);cx['resources']['outstanding_commands']['value']=1
record('command_credit_tightened',V.check_events(p,q,cc,cx))
for field in ('source_reusable','target_reusable','target_visible_to','execution_complete'):
    cc=deepcopy(c);cc['waits']['all']['facts'][field]['value']=None;cc['waits']['all']['facts'][field]['status']='UNKNOWN'
    checked=V.check_events(p,q,cc,ctx);record('missing_'+field,checked,'UNKNOWN')
cc['facts']['configuration_capture_at_issue']['value']=None
bad=deepcopy(q);bad['events'].insert(0,{'kind':'issue','task':'absent'})
record('INVALID_over_UNKNOWN',V.check_events(p,bad,cc,ctx))
for domain in ('real','unknown'):
    cx=deepcopy(ctx);cx['domain']=domain
    checked=V.check_events(p,q,c,cx)
    assert checked['status']!='VALID_UNDER_CONTRACT'
    record('synthetic_domain_not_promoted_'+domain,checked,checked['status'])
save(WORK/'CONDITION_CONTROLS.json',controls)

# The enumerator uses full tile keys, never bytes_per_lane / tensor elements.
from rv_completion_oracle import enumerate_full_tiles
oracle_args=(p,out['rebound_plan'],out['allocated_facts'],out['native_problem'],out['actual_addresses'],
             out['storage_reference']['storage_check']['slot_to_owner'],out['allocation_limits'])
record('completion_capture_false_counterexample',enumerate_full_tiles(*oracle_args,capture=False,credit=2),'COUNTEREXAMPLE')
record('completion_state_budget',enumerate_full_tiles(*oracle_args,capture=True,credit=2,max_states=1),'BOUNDED')

# The unordered co-retention fix still rejects missing or repeated pairs.
for change,expected in [('reverse','VALID_UNDER_CONTRACT'),('omit','INVALID'),('duplicate','INVALID')]:
    req=deepcopy(variant['requirements'])
    if change=='reverse':req['simultaneous_values']=[list(reversed(pair)) for pair in req['simultaneous_values']]
    elif change=='omit':req['simultaneous_values'].pop()
    else:req['simultaneous_values'].append(deepcopy(req['simultaneous_values'][0]))
    record('retention_pairs_'+change,S.check_storage_requirements(variant['program'],variant['plan'],variant['contract'],
        variant['context'],g['allocation_use_index'],g['lifecycle'],req),expected)
# Reusing a slot in a later batch needs the prior store's source release.
s5=bundles['copy_n5'][3];q5=deepcopy(s5['plan']);waits5=[i for i,e in enumerate(q5['events']) if e['kind']=='wait']
del q5['events'][waits5[1]]
record('next_batch_overwrites_pending_store',V.check_events(s5['program'],q5,s5['contract'],s5['context']))

# Actual TIR mutations, with freshly read IR identity and refreshed boundary identity.
module=tvm.ir.load_json(out['schedule_after_address']);reference=out['reference_facts']
from tvm import tir,ir

def mutate_call(mod,ordinal,transform):
    count=[0]
    def change(node):
        if isinstance(node,tir.Call) and getattr(node.op,'name','')=='tir.call_extern' and getattr(node.args[0],'value',None)=='tl.tpu.copy':
            i=count[0];count[0]+=1
            if i==ordinal:return transform(node)
        return None
    gv,func=next(iter(mod.functions.items()));body=tir.stmt_functor.ir_transform(func.body,None,change,['tir.Call'])
    assert count[0]==len(p['tasks']),count
    return ir.IRModule({gv:func.with_body(body)},attrs=mod.attrs)

def check_modified_IR(label,mod):
    (mutations/(label+'.ir.json')).write_text(tvm.ir.save_json(mod))
    try:
        facts=V.read_schedule(mod,reference,p)
        bound={**deepcopy(out['allocated_event_binding']),'IR_digest':facts['IR_digest'],'source_tasks':facts['source_tasks']}
        checked=V.check_relation(reference,facts,p,out['rebound_plan'],c,ctx,bound)
    except Exception as exc:checked={'status':'INVALID','violations':[type(exc).__name__+': '+str(exc)]}
    record(label,checked)

actual_calls=P.source_calls(module,out['allocated_facts'],p)
source_names=[t['name'] for t in p['tasks']]
# Actual source-order table is load0,store0,load1,store1; scheduled is load0,load1,store0,store1.
def wrong_buffer(call):
    args=list(call.args);reg=args[1];load=reg.args[0]
    other=actual_calls[0].args[2].args[0].buffer
    args[1]=tir.Call(reg.dtype,reg.op,[tir.BufferLoad(other,load.indices)]+list(reg.args[1:]))
    return tir.Call(call.dtype,call.op,args,call.span)
check_modified_IR('second_store_reads_first_slot',mutate_call(module,3,wrong_buffer))
def wrong_offset(call):
    args=list(call.args);reg=args[1];load=reg.args[0]
    args[1]=tir.Call(reg.dtype,reg.op,[tir.BufferLoad(load.buffer,[load.indices[0],tir.IntImm('int32',0)])]+list(reg.args[1:]))
    return tir.Call(call.dtype,call.op,args,call.span)
check_modified_IR('second_load_global_offset',mutate_call(module,1,wrong_offset))
check_modified_IR('duplicate_source_span',mutate_call(module,1,lambda call:tir.Call(call.dtype,call.op,call.args,actual_calls[0].span)))
check_modified_IR('missing_source_span',mutate_call(module,1,lambda call:tir.Call(call.dtype,call.op,call.args)))
def swap_seq(node):
    if isinstance(node,tir.SeqStmt) and all(isinstance(x,tir.Evaluate) for x in node.seq):
        seq=list(node.seq);seq[0],seq[1]=seq[1],seq[0];return tir.SeqStmt(seq)
    return None
gv,func=next(iter(module.functions.items()))
check_modified_IR('actual_IR_order_changed',ir.IRModule({gv:func.with_body(tir.stmt_functor.ir_transform(func.body,None,swap_seq,['tir.SeqStmt']))}))
# Modify real allocation attributes, retaining all source tags.
problem=out['native_problem'];name=problem['buffers'][1]['name']
aliased=ir.IRModule({gv:func.with_attr('tilelang.tpu.lmem.address.'+name,0)})
record('actual_native_overlap',SV.check_native(aliased,out['storage_reference']['storage_check']['slot_to_owner'],out['allocation_limits']))
(mutations/'native_overlap.ir.json').write_text(tvm.ir.save_json(aliased))

# Remove one actual fan-out consumer, preserving all other real nodes/tags.
fs=bundles['fanout'][3];fo=bundles['fanout'][4].rv_analysis['shadow_schedule']
fm=tvm.ir.load_json(fo['schedule_after_address']);fg,ff=next(iter(fm.functions.items()))
def omit_consumer(node):
    if isinstance(node,tir.SeqStmt) and all(isinstance(x,tir.Evaluate) for x in node.seq):return tir.SeqStmt(list(node.seq)[:-1])
fm=ir.IRModule({fg:ff.with_body(tir.stmt_functor.ir_transform(ff.body,None,omit_consumer,['tir.SeqStmt']))})
(mutations/'fanout_missing_consumer.ir.json').write_text(tvm.ir.save_json(fm))
facts=V.read_schedule(fm,fo['reference_facts'],fs['program']);binding={**fo['allocated_event_binding'],'IR_digest':facts['IR_digest']}
record('fanout_actual_consumer_omitted',V.check_relation(fo['reference_facts'],facts,fs['program'],fo['rebound_plan'],fs['contract'],fs['context'],binding))

# Freshly rebound C identities, with matching modified logs where applicable.
def check_modified_C(label,modify,logs=None):
    code={'source':modify(out['schedule_source']),'events':deepcopy(out['schedule_analysis']['emission_events']),
          'format':'rv-copy-add-C-v1'}
    for e in code['events']:
        if e['kind']=='operation':e['emitted_c']=modify(e['emitted_c'])
    if logs:logs(code['events'])
    observed=deepcopy(out['schedule_analysis']['lifecycle'])
    observed['scope']['code_id']='generated-C-sha256:'+raw_sha(code['source'])
    checked=V.check_c(observed,code,out['allocated_facts']['source_tasks'],out['rebound_plan'],out['storage_reference']['shadow_source'])
    (mutations/(label+'.c')).write_text(code['source']);save(mutations/(label+'.json'),{'program':observed,'code':code,'result':checked})
    record(label,checked)
check_modified_C('C_wrong_TR',lambda s:s.replace('rvt_tr(9,','rvt_tr(10,'))
check_modified_C('C_wrong_issue_register',lambda s:s.replace('rvt_dma_ld(9, 32)','rvt_dma_ld(10, 32)'))
check_modified_C('C_wrong_dtype',lambda s:s.replace('PRECISION(DT_FP16)','PRECISION(DT_FP32)'))
check_modified_C('C_unknown_call',lambda s:s.replace('  __tilelang_shadow_wait(4);','  unknown_side_effect();\n  __tilelang_shadow_wait(4);'))
check_modified_C('C_missing_final_abstract_wait',lambda s:s.replace('  __tilelang_shadow_wait(9);\n',''),
                 lambda es:es.__setitem__(slice(None),[e for e in es if not(e['kind']=='shadow_wait' and e['event_id']=='9')]))
check_modified_C('C_wrong_wait_id_log_rebound',lambda s:s.replace('__tilelang_shadow_wait(4)','__tilelang_shadow_wait(3)'),
                 lambda es:[e.update(event_id='3') for e in es if e['kind']=='shadow_wait' and e['event_id']=='4'])
check_modified_C('C_marker_before_issue',lambda s:s.replace('  __tilelang_shadow_wait(4);\n','').replace('  rvt_dma_ld(9, 32);','  __tilelang_shadow_wait(4);\n  rvt_dma_ld(9, 32);',1))
check_modified_C('C_missing_stride_initialization',lambda s:s.replace('  tpu_aligned_stride(&rv_shadow_slot0.stride, 0, &rv_shadow_slot0.shape, DT_FP16);\n',''))
# Move a real declaration after its use (even after identity/fragment rebinding).
import re
initial=re.search(r'^  __tilelang_tpu_tensor_info A = .*;\n',out['schedule_source'],re.M)
if initial:
    definition=initial[0]
    check_modified_C('C_parent_or_metadata_after_use',lambda s:s.replace(definition,'').replace('  __tilelang_shadow_wait(4);',definition+'  __tilelang_shadow_wait(4);'))
check_modified_C('C_comment_is_not_wait',lambda s:s.replace('  __tilelang_shadow_wait(4);','/*\n  __tilelang_shadow_wait(4);\n*/'))
check_modified_C('C_unconditional_guard_removed',lambda s:s.removeprefix(V.GUARD))

# Native entry rejects malformed event sidecars and wrong actual node handles.
ffi=tvm._ffi.get_global_func('target.describe.tilelang_rv_shadow_schedule')
target=tvm.target.Target('tpu -mcpu=bm1690e -tpu-programming-model=rv')
native_attempts=[]
def native_reject(label,descriptor,calls,mod=module):
    try:
        ffi(mod,target,tvm.runtime.convert(descriptor),tvm.runtime.convert(calls))
        checked={'status':'ACCEPTED'}
    except Exception as exc:checked={'status':'INVALID','error':str(exc)}
    native_attempts.append({'name':label,'accepted':checked['status']=='ACCEPTED'})
    record(label,checked)
for label,change in [('native_missing_final_wait',lambda es:es.pop()),
                     ('native_wait_omits_prefix',lambda es:es[4].update(covers='0')),
                     ('native_duplicate_task',lambda es:es.__setitem__(slice(2,4),deepcopy(es[:2]))),
                     ('native_future_coverage',lambda es:es[4].update(covers='0,1,2')),
                     ('native_nonadjacent_config',lambda es:es[1].update(kind='wait'))]:
    descriptor=deepcopy(out['native_descriptor']);change(descriptor);native_reject(label,descriptor,actual_calls)
wrong_calls=list(actual_calls);wrong_calls[0],wrong_calls[2]=wrong_calls[2],wrong_calls[0]
native_reject('native_wrong_source_node_table',out['native_descriptor'],wrong_calls)
save(WORK/'NATIVE_NEGATIVE_CALLS.json',native_attempts)

# Old bound-text inspection and permit cannot authorize this new artifact.
from tilelang.engine.rv_plan_verify import verify_plan
from tilelang.engine.rv_lowering_check import check_candidate
from tilelang.engine.rv_model_binding import admit_private_build
from types import SimpleNamespace
candidate=deepcopy(out);candidate.update(candidate_source=out['schedule_source'],execution_allowed=False,automatic_application_allowed=False)
obj=SimpleNamespace(as_dict=lambda:deepcopy(candidate))
args=(p,q,c,ctx,verify_plan(p,q,c,ctx),{'source':original.kernel_source}, {},{},obj)
legacy=check_candidate(*args);record('old_bound_text_inspection_rejects_shadow_schedule',legacy)
try:
    admit_private_build(obj,legacy,inputs_digest=digest(legacy.get('input_fingerprints')),toolchain_sha256='0'*64,
                        purpose='model_library',inspection_args=args)
    permission={'status':'ACCEPTED'}
except Exception as exc:permission={'status':'INVALID','error':str(exc)}
record('old_private_build_permit_rejects_new_artifact',permission)

# Fault injection, stale identities and caller flags cannot poison normal C or
# later candidates. The compiler sees live input modules, never report-only input.
for label,bad in [('caller_proven_flag',{**deepcopy(spec),'proven':True}),
                  ('caller_execution_flag',{**deepcopy(spec),'execution_allowed':True})]:
    bad_result=compile_(f,**options,rv_shadow_schedule=bad)
    assert bad_result.kernel_source==original.kernel_source
    record(label,{'status':'INVALID' if bad_result.rv_analysis['shadow_schedule']['status']=='SHADOW_SCHEDULE_REJECTED' else 'ACCEPTED'})
for label,obj,attribute in [('event_consumer_failure',P,'reorder'),('independent_check_failure',V,'check_relation'),('actual_C_check_failure',V,'check_c')]:
    with patch.object(obj,attribute,side_effect=RuntimeError(label)):
        failed=compile_(f,**options,rv_shadow_schedule=spec)
    assert failed.kernel_source==original.kernel_source
    assert {k:v for k,v in failed.rv_analysis.items() if k!='shadow_schedule'}==g
    record(label,{'status':'INVALID' if failed.rv_analysis['shadow_schedule']['status']=='SHADOW_SCHEDULE_REJECTED' else 'ACCEPTED',
                  'counts':failed.rv_analysis['shadow_schedule']['counts']})
# Get real requirements independently; no synthetic fallback.
rq=g['plan_preview']['candidates'][0]['plan']
real_spec={'program':g['lifecycle'],'plan':rq,'contract':g['capability_contract'],'context':g['verification_context'],
 'requirements':S.describe_storage_requirements(g['lifecycle'],rq,g['capability_contract'],g['verification_context'],g['allocation_use_index'],g['lifecycle'])}
real_result=compile_(f,**options,rv_shadow_schedule=real_spec)
real_out=real_result.rv_analysis['shadow_schedule'];save(WORK/'real_control.json',real_out)
assert real_out['event_check']['status']=='UNKNOWN' and real_out['counts']['IR_reordered']==0
record('real_UNKNOWN_no_synthetic_fallback',{'status':'UNKNOWN'},'UNKNOWN')
stale=deepcopy(spec);stale['requirements']['uses'][0]['origin']='other-program'
stale_result=compile_(f,**options,rv_shadow_schedule=stale)
assert stale_result.kernel_source==original.kernel_source
record('changed_request_not_trusted',{'status':'INVALID' if stale_result.rv_analysis['shadow_schedule']['status']=='SHADOW_SCHEDULE_REJECTED' else 'ACCEPTED'})
repeat=compile_(f,**options,rv_shadow_schedule=spec);repeat_out=repeat.rv_analysis['shadow_schedule']
if repeat_out!=out:
    save(WORK/'repeat_mismatch.json',dict(first=out,repeated=repeat_out))
assert repeat_out==out, sorted(k for k in set(out)|set(repeat_out) if repeat_out.get(k)!=out.get(k))
repeat_out['schedule_source']='caller mutation'
assert result.rv_analysis['shadow_schedule']['schedule_source']==out['schedule_source']
assert digest(spec)==digest(json.loads((WORK/'copy_n2/request_source.json').read_text())['spec'])
save(WORK/'NEGATIVES.json',negative);save(WORK/'IDENTITY.json',IDENTITY)
print('CHECKS',len(negative),'compiler calls',len(compiles),'main cases',len(cases),'manual variants',1,flush=True)
