# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Conditional model wait text from live Shadow IR; no SDK execution.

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
from tilelang.engine import rv_wait_binding as W, rv_wait_binding_check as V
from tilelang.engine import rv_shadow_schedule_check as OLD
options={'rv_taskgraph':'explain','rv_plan_preview':'async_bounded','rv_mapping_preview':'describe'}
bundles={};rows=[];checks=[]
def record(label,result,expected):
    checks.append({'name':label,'expected':expected,'result':result})
    save(WORK/'CHECKS.json',checks)
    assert result['status']==expected,(label,result.get('violations'),result.get('diagnostics'))
for label,f in [('copy_n2',make(2)),('copy_n1',make(1)),('copy_n5',make(5))]:
    d=WORK/label;d.mkdir();captured=[];old=E.allocation_use_index
    def capture(i,b,a,p):
        captured.append((i,b,a));return old(i,b,a,p)
    with patch.object(E,'allocation_use_index',side_effect=capture):orig=compile_(f,**options)
    g=orig.rv_analysis
    for stage,mod in zip(('input','before_address','after_address'),captured[0]):
        (d/(stage+'.ir.json')).write_text(tvm.ir.save_json(mod));(d/(stage+'.tir')).write_text(mod.script())
    (d/'R.c').write_text(orig.kernel_source);save(d/'original_analysis.json',g)
    p=g['lifecycle'];sp,sc,sx=A.async_synthetic_projection(p,capacity=262144,budget=1024,outstanding=2,
        wait_coverage='all_prior_tasks',capture_at_issue=True)
    preview=A.propose_async_plans(sp,sc,sx)
    mapping=B.describe_candidates(sp,sc,sx,preview,real_origin={'program':p,'code':g['mapping_preview']['code_observation']},
                                  ir_index=g['allocation_use_index'])
    spec={'program':sp,'plan':preview['candidates'][1]['plan'],'contract':sc,'context':sx,
          'requirements':mapping['candidates'][1]['storage_requirements']}
    save(d/'request_source.json',{'spec':spec,'preview':preview,'changed_fields':changed(
        {'program':p,'contract':g['capability_contract'],'context':g['verification_context']},
        {'program':sp,'contract':sc,'context':sx})})
    got=compile_(f,**options,rv_shadow_schedule=spec,rv_model_wait_binding={'builds':REVIEWED_BUILDS})
    shadow=got.rv_analysis['shadow_schedule'];out=got.rv_analysis['model_wait_binding']
    save(d/'schedule_result.json',shadow);save(d/'wait_result.json',out)
    print(label,out['status'],out['diagnostics'],flush=True)
    assert out['status']=='CONDITIONAL_MODEL_WAIT_OBSERVED',out
    assert out['real_plan_check']['status']=='UNKNOWN',out['real_plan_check']
    assert out['kernel_exit_check']['status']=='UNKNOWN',out['kernel_exit_check']
    assert got.kernel_source==orig.kernel_source
    assert {k:v for k,v in got.rv_analysis.items() if k not in ('shadow_schedule','model_wait_binding')}==g
    for stage in ('schedule_before_address','schedule_after_address'):
        (d/(stage+'.ir.json')).write_text(shadow[stage])
    (d/'unbound.c').write_text(shadow['schedule_source']);(d/'conditional.c').write_text(out['bound_source'])
    rows.append({'case':label,'counts':out['counts'],'body_waits':out['concrete_body_waits'],
                 'wrapper_waits':out['wrapper_SDK_calls'],'plan':out['real_plan_check']['status'],
                 'kernel_exit':out['kernel_exit_check']['status'],'condition_instance':out['condition_instance_status']})
    bundles[label]=(f,g,spec,got)
save(WORK/'RESULTS.json',rows);save(WORK/'IDENTITY.json',IDENTITY)

f,g,spec,base=bundles['copy_n2'];shadow=base.rv_analysis['shadow_schedule'];out=base.rv_analysis['model_wait_binding']
variant=deepcopy(spec);es=variant['plan']['events'];es[:4]=es[2:4]+es[:2]
variant['requirements']=S.describe_storage_requirements(variant['program'],variant['plan'],variant['contract'],
    variant['context'],g['allocation_use_index'],g['lifecycle'])
v=compile_(f,**options,rv_shadow_schedule=variant,rv_model_wait_binding={'builds':REVIEWED_BUILDS})
vo=v.rv_analysis['model_wait_binding'];vs=v.rv_analysis['shadow_schedule']
save(WORK/'variant.json',{'spec':variant,'shadow':vs,'wait':vo})
assert vo['status']=='CONDITIONAL_MODEL_WAIT_OBSERVED'
assert vo['bound_source']!=out['bound_source'] and v.kernel_source==base.kernel_source
rows.append({'case':'manual_load_variant','counts':vo['counts'],'body_waits':vo['concrete_body_waits'],
             'wrapper_waits':1,'plan':vo['real_plan_check']['status']})
save(WORK/'RESULTS.json',rows)

def assert_shadow_unchanged(before, after, specification):
    # Fresh TVM maps can serialize in another order, changing IR digests and
    # analysis-local buffer ordinals. Compare actual modules, complete node
    # facts and literal C, then independently recheck each new identity.
    assert before['schedule_source'] == after['schedule_source']
    assert before['storage_reference']['shadow_source'] == after['storage_reference']['shadow_source']
    for key in ('actual_addresses', 'native_problem', 'rebound_plan'):
        assert before[key] == after[key], key
    for key in ('reference_facts', 'scheduled_facts', 'allocated_facts'):
        assert {k:v for k,v in before[key].items() if k!='IR_digest'} == {
            k:v for k,v in after[key].items() if k!='IR_digest'}, key
    for key in ('schedule_before_address', 'schedule_after_address'):
        assert tvm.ir.structural_equal(tvm.ir.load_json(before[key]), tvm.ir.load_json(after[key])), key
    p,c,ctx=(specification[k] for k in ('program','contract','context'))
    for sh in (before, after):
        actual=tvm.ir.load_json(sh['schedule_after_address'])
        assert digest(sh['schedule_after_address'])==sh['allocated_facts']['IR_digest']
        facts=OLD.read_schedule(actual,sh['reference_facts'],p)
        assert {k:v for k,v in facts.items() if k!='IR_digest'} == {
            k:v for k,v in sh['allocated_facts'].items() if k!='IR_digest'}
        checked=OLD.check_relation(sh['reference_facts'],sh['allocated_facts'],p,sh['rebound_plan'],
                                  c,ctx,sh['allocated_event_binding'])
        assert checked['status']=='VALID_UNDER_CONTRACT',checked
        code={'source':sh['schedule_source'],'events':sh['schedule_analysis']['emission_events'],
              'format':'rv-copy-add-C-v1'}
        checked=OLD.check_c(sh['schedule_analysis']['lifecycle'],code,facts['source_tasks'],
                            sh['rebound_plan'],sh['storage_reference']['shadow_source'])
        assert checked['status']=='VALID_UNDER_CONTRACT',checked

# Semantic C mutations with freshly rebound text identities, not hash-only refusals.
mutdir=WORK/'mutations';mutdir.mkdir()
def ccheck(label,text,events=None):
    p=deepcopy(out['bound_analysis']['lifecycle']);p['scope']['code_id']='generated-C-sha256:'+raw_sha(text)
    code={'source':text,'events':deepcopy(events if events is not None else out['bound_analysis']['emission_events']),'format':'rv-copy-add-C-v1'}
    save(mutdir/(label+'.json'),{'program':p,'code':code})
    z=V.check_c(p,code,shadow['allocated_facts']['source_tasks'],shadow['rebound_plan'],
                shadow['storage_reference']['shadow_source'],out['rule'])
    record(label,z,'INVALID')
s=out['bound_source'];call='  rvt_sync_i(0, 0);\n'
ccheck('wrong_tag',s.replace(call,'  rvt_sync_i(1, 0);\n',1))
ccheck('wrong_engine',s.replace(call,'  rvt_sync_i(0, 1);\n',1))
ccheck('missing_first',s.replace(call,'',1))
ccheck('duplicate',s.replace(call,call+call,1))
pos=s.rfind(call);ccheck('missing_final_wrapper_not_enough',s[:pos]+s[pos+len(call):])
ccheck('comment_fake',s.replace(call,'  // rvt_sync_i(0, 0);\n',1))
ccheck('string_fake',s.replace(call,'  "rvt_sync_i(0, 0);";\n',1))
first=s.index(call);start=s.index('  rvt_dma_ld(')
ccheck('inside_config_group',s[:start]+call+s[start:first]+s[first+len(call):])
first=s.index(call);start=s.index('  rvt_gr(')
ccheck('wait_before_issue',s[:start]+call+s[start:first]+s[first+len(call):])
ccheck('wrong_config',s.replace('rvt_dma_ld(9, 32)','rvt_dma_ld(8, 32)',1))
ccheck('guard_macro',s.replace(W.GUARD,'#ifdef ENABLE\n'+W.GUARD+'#endif\n'))
logs=deepcopy(out['bound_analysis']['emission_events'])
next(e for e in logs if e['kind']=='shadow_model_wait')['event_id']='0'
ccheck('log_disagrees',s,logs)

# No producer is called by these source/rule/actual-C checks.
def bindcheck(label,obs=None,rule=None,specification=None,sh=None):
    z=V.check_binding(g,specification or spec,sh or shadow,obs or out['real_observation'],rule or out['rule'],out['source_identity'])
    record(label,z,'INVALID')
for label,mut in [
 ('caller_proven',lambda x:x.update(proven=True)),
 ('conditions_asserted',lambda x:x['conditions'][0].update(established=True)),
 ('host_right',lambda x:x['rights_if_conditions_hold'].update(host_visible='EVIDENCE_SUPPORTED')),
 ('capture_is_not_source_release',lambda x:x['rights_if_conditions_hold'].update(configuration_capture_at_issue='EVIDENCE_SUPPORTED')),
 ('board_domain',lambda x:x['scope'].update(runtime_mode='hardware')),
 ('other_SDK',lambda x:x['builds'].update(engine='0'*64)),
 ('different_parameter',lambda x:x['parameters'].update(tag=1)),
]:
    rule=deepcopy(out['rule']);mut(rule);bindcheck(label,rule=rule)
obs=deepcopy(out['real_observation']);obs['context']['resources']['outstanding_commands']={'status':'ASSUMED','value':2,'evidence':['synthetic']}
bindcheck('synthetic_credit',obs=obs)
obs=deepcopy(out['real_observation']);obs['contract']=deepcopy(spec['contract'])
bindcheck('synthetic_rights',obs=obs)
obs=deepcopy(out['real_observation']);obs['program']['tasks'].reverse();obs['plan']['program_digest']=digest(obs['program'])
obs['plan']['task_sources']={t['name']:digest(t) for t in obs['program']['tasks']}
bindcheck('redefine_original_order',obs=obs)
obs=deepcopy(out['real_observation']);obs['plan']['allocations'][next(k for k,a in obs['plan']['allocations'].items() if a['space']=='LMEM')]['native']['address']=128
bindcheck('changed_native_address',obs=obs)
obs=deepcopy(out['real_observation']);obs['plan']['events'][4]['covers'].pop()
bindcheck('missing_prefix_known_INVALID_over_UNKNOWN',obs=obs)
for label,fn in [('future',lambda x:x['events'][4]['covers'].append(x['events'][5]['task'])),
                 ('duplicate_cover',lambda x:x['events'][4]['covers'].append(x['events'][4]['covers'][0])),
                 ('remove_final',lambda x:x['events'].pop())]:
    q=deepcopy(out['real_observation']['plan']);fn(q);record(label,V.prefixes(g['lifecycle'],q),'INVALID')
# Old marker grammar remains strict for the new concrete wait type.
record('old_unbound_checker_rejects_new_format',
    OLD.check_c(out['bound_analysis']['lifecycle'],{'source':s,'events':out['bound_analysis']['emission_events'],'format':'rv-copy-add-C-v1'},
                shadow['allocated_facts']['source_tasks'],shadow['rebound_plan'],shadow['storage_reference']['shadow_source']),'INVALID')

# New artifact cannot enter old private-build admission, regardless of caller flags.
from tilelang.engine.rv_model_binding import admit_private_build
class Candidate:
    def as_dict(self):return {'kind':W.KIND,'candidate_source':s,'execution_allowed':True}
try:
    admit_private_build(Candidate(),{'status':'VALID_UNDER_CONTRACT'},inputs_digest='x',toolchain_sha256='0'*64,
                        purpose='model_library',inspection_args=())
except Exception as exc:
    checks.append({'name':'old_permit_rejects','exception':type(exc).__name__})
else:raise AssertionError('new artifact entered old permit')

# Fresh failed binding call cannot change ordinary C or the M24 outlet.
bad=deepcopy(REVIEWED_BUILDS);bad['engine']='0'*64
failed=compile_(f,**options,rv_shadow_schedule=spec,rv_model_wait_binding={'builds':bad})
assert failed.rv_analysis['model_wait_binding']['status']=='WAIT_BINDING_REJECTED'
assert failed.kernel_source==base.kernel_source
save(WORK/'FAULT_BINDING_COMPARISON.json',{'before':shadow,'after':failed.rv_analysis['shadow_schedule'],
     'changed_fields':changed(shadow,failed.rv_analysis['shadow_schedule'])})
assert_shadow_unchanged(shadow,failed.rv_analysis['shadow_schedule'],spec)
with patch.object(tvm._ffi,'get_global_func',wraps=tvm._ffi.get_global_func) as ffi:
    realget=ffi._mock_wraps
    def fault(name,*a,**kw):
        if name=='target.describe.tilelang_rv_conditional_model_wait':raise RuntimeError('injected native lookup failure')
        return realget(name,*a,**kw)
    ffi.side_effect=fault
    failed2=compile_(f,**options,rv_shadow_schedule=spec,rv_model_wait_binding={'builds':REVIEWED_BUILDS})
assert failed2.rv_analysis['model_wait_binding']['status']=='WAIT_BINDING_REJECTED'
save(WORK/'FAULT_RECOVERY.json',{'failed':failed2.rv_analysis['model_wait_binding'],
     'shadow':failed2.rv_analysis['shadow_schedule']})
assert failed2.kernel_source==base.kernel_source
assert failed2.rv_analysis['shadow_schedule']['status']=='SHADOW_SCHEDULE_OBSERVED'
assert failed2.rv_analysis['shadow_schedule']['schedule_source']==shadow['schedule_source']
recovery=compile_(f,**options,rv_shadow_schedule=spec,rv_model_wait_binding={'builds':REVIEWED_BUILDS})
recovered=recovery.rv_analysis['model_wait_binding']
assert recovered['status']=='CONDITIONAL_MODEL_WAIT_OBSERVED'
assert recovered['bound_source']==out['bound_source'] and recovery.kernel_source==base.kernel_source
# Return mutation cannot poison the fixed rule or subsequent real-source checks.
clone=deepcopy(out);clone['rule']['conditions'][0]['established']=True
assert W.reviewed_rule(out['rule']['scope'],REVIEWED_BUILDS)==out['rule']
save(WORK/'CHECKS.json',checks)
save(WORK/'SUMMARY.json',{'cases':len(rows),'compile_calls':len(compiles),'checks':len(checks),
    'fault_injection_compiles':2,'recovery_compiles':1,'CPU_only':True,'execution_allowed':False})
print(json.dumps({'status':'PASS','cases':rows,'checks':len(checks),'compile_calls':len(compiles)}),flush=True)
