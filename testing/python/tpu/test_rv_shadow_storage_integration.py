# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Bounded Shadow IR, native reservation and C observation from real inputs.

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
    compiles.append({k: (digest(v) if k == "rv_shadow_storage" else deepcopy(v)) for k,v in kw.items()})
    artifact=lower(f,target='tpu -mcpu=bm1690e -tpu-programming-model=rv',runtime_only=True,runtime_mode='cmodel',
        rv_mapping_source_identity={k:IDENTITY[k] for k in ('compiler_library','compiler_sha256','tvm_library','tvm_sha256')},**kw)
    compiles[-1]['result_shadow_counts']=deepcopy((artifact.rv_analysis or {}).get('shadow_storage',{}).get('counts'))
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

options={'rv_taskgraph':'explain','rv_plan_preview':'async_bounded','rv_mapping_preview':'describe'}
cases=[]; bundles={}
for label,f in [('copy_n2',make(2)),('copy_n5',make(5)),('two_live_local',separate()),
                ('fanout',fanout()),('copy_n1',make(1)),('copy_n8',make(8)),('overwrite',overwrite())]:
    folder=WORK/label;folder.mkdir()
    captured=[]
    original_index=E.allocation_use_index
    def capture(original,before,after,p):
        captured.append((original,before,after))
        return original_index(original,before,after,p)
    with patch.object(E,'allocation_use_index',side_effect=capture):
        original=compile_(f,**options)
    g=original.rv_analysis
    for stage,module in zip(('input','before_address','after_address'),captured[-1]):
        (folder/(stage+'.ir.json')).write_text(tvm.ir.save_json(module))
        (folder/(stage+'.tir')).write_text(module.script())
    (folder/'R.c').write_text(original.kernel_source)
    save(folder/'original_analysis.json',g)
    p=g['lifecycle'];sp,sc,sctx=A.async_synthetic_projection(p,capacity=262144,budget=1024,outstanding=2,
            wait_coverage='all_prior_tasks',capture_at_issue=True)
    preview=A.propose_async_plans(sp,sc,sctx)
    candidates=B.describe_candidates(sp,sc,sctx,preview,
        real_origin={'program':p,'code':g['mapping_preview']['code_observation']},ir_index=g['allocation_use_index'])
    selected=1
    spec={'program':sp,'plan':preview['candidates'][selected]['plan'],'contract':sc,'context':sctx,
          'requirements':candidates['candidates'][selected]['storage_requirements']}
    save(folder/'request_source.json',{'preview':preview,'mapping':candidates,'spec':spec,
         'changed_fields':changed({'program':p,'contract':g['capability_contract'],'context':g['verification_context']},
                                  {'program':sp,'contract':sc,'context':sctx})})
    result=compile_(f,**options,rv_shadow_storage=spec)
    assert result.kernel_source==original.kernel_source
    out=result.rv_analysis['shadow_storage']
    save(folder/'shadow_result.json',out)
    for key in ('shadow_before_address','shadow_after_address'):
        if key in out:
            (folder/(key+'.ir.json')).write_text(out[key])
            (folder/(key+'.tir')).write_text(tvm.ir.load_json(out[key]).script())
    if 'shadow_source' in out:(folder/'shadow.c').write_text(out['shadow_source'])
    print(label,out['status'],out['diagnostics'],out['counts'],flush=True)
    assert out['status']=='SHADOW_STORAGE_OBSERVED',out['diagnostics']
    cases.append({'case':label,'counts':out['counts'],'greedy':out['greedy_addresses'],'actual':out['actual_addresses'],
        'operations':len(p['tasks']),'slots':len(spec['requirements']['slots']),
        'unused_entries':len(spec['requirements']['unused_local_entries']),
        'reservation_bytes':out['reservation_bytes'],'real_admission':out['real_semantic_admission'],
        'rebound_candidate':out['candidate_rebinding']['validation']['status']})
    bundles[label]=(f,original,captured[-1],spec,result)
    assert {k:v for k,v in result.rv_analysis.items() if k!='shadow_storage'}==g
    assert out['storage_check']['status']==out['address_check']['status']=='VALID_UNDER_CONTRACT'
    assert not out['execution_allowed'] and not out['production_applied'] and not out['async_schedule_applied']

# Substantive node/address/C mutations, with fresh actual output identities.
from tilelang.engine import rv_shadow_storage as P, rv_shadow_check as V
negative=[]; mutations=WORK/'mutations';mutations.mkdir()

def module_with(module,body):
    gv,fn=next(iter(module.functions.items()))
    return tvm.IRModule({gv:fn.with_body(body)},attrs=module.attrs)


def calls_of(module):
    found=[]
    tvm.tir.stmt_functor.post_order_visit(next(iter(module.functions.values())).body,
        lambda n: found.append(n) if isinstance(n,tvm.tir.Evaluate) else None)
    return found


def edit_calls(module,changes):
    ordinal=[0]
    def change(node):
        if isinstance(node,tvm.tir.Evaluate):
            i=ordinal[0];ordinal[0]+=1
            return changes.get(i,lambda n:n)(node)
        return node
    return module_with(module,tvm.tir.stmt_functor.ir_transform(
        next(iter(module.functions.values())).body,None,change))


def operand(stmt,i,buffer=None,indices=None,extent=None):
    call=stmt.value;args=list(call.args);region=args[i+1];parts=list(region.args);load=parts[0]
    parts[0]=tvm.tir.BufferLoad(buffer if buffer is not None else load.buffer,
                              indices if indices is not None else load.indices)
    if extent is not None:parts[2:]=extent
    args[i+1]=tvm.tir.Call(region.dtype,region.op,parts)
    return tvm.tir.Evaluate(tvm.tir.Call(call.dtype,call.op,args))


def check_mutant(case,label,mod):
    _,original,modules,spec,result=bundles[case];out=result.rv_analysis['shadow_storage']
    # check_ir re-reads the changed module. No stale candidate hash is used.
    check,_,facts=V.check_ir(modules[1],mod,original.rv_analysis['lifecycle'],
        original.rv_analysis['allocation_use_index'],spec['requirements'],out['provenance'])
    assert check['status']=='INVALID',(label,check)
    assert 'stale_provenance' not in check['violations'],(label,check)
    (mutations/(label+'.ir.json')).write_text(tvm.ir.save_json(mod))
    save(mutations/(label+'.check.json'),check)
    negative.append({'case':label,'kind':'actual_TIR','violations':check['violations']})


def strip_allocations(module):
    node=next(iter(module.functions.values())).body;owners=[]
    while isinstance(node,tvm.tir.Allocate):
        assert isinstance(node.body,tvm.tir.DeclBuffer)
        owners.append(node.body.buffer);node=node.body.body
    return owners,list(node.seq)


def wrap(module,buffers,statements):
    body=tvm.tir.SeqStmt(statements)
    for b in reversed(buffers):
        body=tvm.tir.Allocate(b.data,b.dtype,b.shape,tvm.tir.const(True,'bool'),tvm.tir.DeclBuffer(b,body))
    return module_with(module,body)


f,original,modules,spec,result=bundles['copy_n2'];out=result.rv_analysis['shadow_storage']
shadow=tvm.ir.load_json(out['shadow_before_address']);assigned=tvm.ir.load_json(out['shadow_after_address'])
buffers,stmts=strip_allocations(shadow)
check_mutant('copy_n2','second_read_uses_first_value',edit_calls(shadow,{3:lambda n:operand(n,0,buffers[0])}))
check_mutant('copy_n2','second_write_wrong_slot',edit_calls(shadow,{2:lambda n:operand(n,1,buffers[0])}))
check_mutant('copy_n2','GMEM_offset_changed',edit_calls(shadow,{1:lambda n:operand(n,1,indices=[0,32])}))
check_mutant('copy_n2','partial_extent',edit_calls(shadow,{0:lambda n:operand(n,1,extent=[4,16])}))
old_local=calls_of(modules[1])[0].value.args[2].args[0].buffer
check_mutant('copy_n2','original_Var_left_dangling',edit_calls(shadow,{3:lambda n:operand(n,0,old_local)}))
twin=tvm.tir.decl_buffer([4,32],'float16',name=buffers[0].name,scope='shared.dyn')
assert twin.data.name==buffers[0].data.name and not twin.data.same_as(buffers[0].data)
check_mutant('copy_n2','same_name_different_Var',edit_calls(shadow,{1:lambda n:operand(n,0,twin)}))
strided=tvm.tir.decl_buffer([4,32],'float16',data=buffers[0].data,strides=[32,1])
check_mutant('copy_n2','noncanonical_stride',edit_calls(shadow,{1:lambda n:operand(n,0,strided)}))
for label,kw in [('nondefault_data_alignment',{'data_alignment':128}),
                 ('broadcast_buffer_type',{'buffer_type':'auto_broadcast'})]:
    view=tvm.tir.decl_buffer([4,32],'float16',data=buffers[0].data,**kw)
    check_mutant('copy_n2',label,edit_calls(shadow,{1:lambda n:operand(n,0,view)}))
root_allocate=next(iter(shadow.functions.values())).body
annotated=tvm.tir.Allocate(root_allocate.buffer_var,root_allocate.dtype,root_allocate.extents,
    root_allocate.condition,root_allocate.body,annotations={'unknown_storage_effect':1})
check_mutant('copy_n2','allocation_annotation_discarded',module_with(shadow,annotated))
extra=tvm.tir.decl_buffer([4,32],'float16',name='unused',scope='shared.dyn')
check_mutant('copy_n2','unused_entry_allocated',wrap(shadow,buffers+[extra],stmts))
narrow=tvm.tir.Allocate(buffers[0].data,buffers[0].dtype,buffers[0].shape,tvm.tir.const(True,'bool'),
                        tvm.tir.DeclBuffer(buffers[0],stmts[0]))
check_mutant('copy_n2','allocation_does_not_dominate_consumer',wrap(shadow,[buffers[1]],[narrow]+stmts[1:]))
check_mutant('copy_n2','extra_fake_operation',wrap(shadow,buffers,stmts+[tvm.tir.Evaluate(0)]))
for case,label in [('fanout','fanout_consumer_missing'),('overwrite','overwritten_write_deleted')]:
    mod=tvm.ir.load_json(bundles[case][4].rv_analysis['shadow_storage']['shadow_before_address'])
    bb,ss=strip_allocations(mod)
    check_mutant(case,label,wrap(mod,bb,ss[:-1] if case=='fanout' else ss[1:]))

# Native result mutations are read from the actual attrs, not supplied reports.
gv,fn=next(iter(assigned.functions.items()))
for label,key,value in [
    ('native_slots_collapsed','tilelang.tpu.lmem.address.'+out['native_problem']['buffers'][1]['name'],0),
    ('native_unaligned','tilelang.tpu.lmem.address.'+out['native_problem']['buffers'][0]['name'],1),
    ('native_size_changed','tilelang.tpu.lmem.problem.buffer.0.size',32),
    ('native_capacity_changed','tilelang.tpu.lmem.problem.capacity',64)]:
    mod=tvm.IRModule({gv:fn.with_attr(key,value)},attrs=assigned.attrs)
    check=V.check_native(mod,out['storage_check']['slot_to_owner'],out['resource_conditions']['offline_limits'])
    assert check['status']=='INVALID',check
    (mutations/(label+'.ir.json')).write_text(tvm.ir.save_json(mod));save(mutations/(label+'.check.json'),check)
    negative.append({'case':label,'kind':'actual_native_IR','violations':check['violations']})

# Scope and stale-selector boundaries; none are converted to synthetic facts.
fn=next(iter(modules[1].functions.values()));gv=next(iter(modules[1].functions))
unknown_alias=tvm.IRModule({gv:fn.with_attr('tir.noalias',False)},attrs=modules[1].attrs)
dynamic=module_with(modules[1],tvm.tir.For(fn.body.loop_var,0,tvm.tir.Var('unknown_n','int32'),
                                        fn.body.kind,fn.body.body))
for label,mod in [('no_noalias',unknown_alias),('dynamic_loop',dynamic)]:
    try:V.read_ir(mod)
    except ValueError as exc:negative.append({'case':label,'kind':'scope_rejection','reason':str(exc)})
    else:raise AssertionError(label)
loc=original.rv_analysis['allocation_use_index']['task_uses'][original.rv_analysis['lifecycle']['tasks'][0]['name']][1]['sites']['before_address']
try:E.resolve_storage_site(shadow,original.rv_analysis['allocation_use_index'],'before_address',loc)
except ValueError:negative.append({'case':'original_selector_on_shadow','kind':'stale_selector','status':'rejected'})
else:raise AssertionError('stale selector accepted')

# Bound the cell domain before constructing a product, including saved inputs.
huge=deepcopy(out['shadow_facts'])
for access in huge['operations'][0]['accesses']:access['region']=[[0,10**9],[0,10**9]]
try:V.value_trace(huge)
except ValueError:negative.append({'case':'cell_budget_before_expansion','kind':'bounded_check','status':'rejected'})
else:raise AssertionError('unbounded cell expansion')

# Actual C edits are rebound to fresh C identities before observation.
shadow_program=out['shadow_analysis']['lifecycle'];source=out['shadow_source']
old_code={'source':original.kernel_source,'events':original.rv_analysis['emission_events'],'format':'rv-copy-add-C-v1'}
wait='rvt_sync_i('+', '.join(out['C_check']['wrapper_wait']['args'])+');'
texts={
    'C_register':source.replace('rvt_dma_ld(9, 32)','rvt_dma_ld(8, 32)',1),
    'C_global_stride':source.replace('.stride = {256, 64, 64, 1}', '.stride = {256, 32, 32, 1}',1),
    'C_dtype':source.replace('PRECISION(DT_FP16)','PRECISION(DT_FP32)',1),
    'C_address':source.replace('.addr = 64,','.addr = 0,',1),
    'C_wrapper_deleted':source.replace(wait,'',1),
    'C_extra_wait':source.replace('rvt_dma_ld(9, 32);','rvt_dma_ld(9, 32);'+wait,1),
    'C_guard_missing':source.removeprefix(V.GUARD),
    'C_extra_file_effect':source+'\nint extra_state = external_function();\n',
}
for label,text in texts.items():
    assert text!=source,label
    pp=deepcopy(shadow_program);pp['scope']['code_id']='generated-C-sha256:'+raw_sha(text)
    cc={'source':text,'events':out['shadow_analysis']['emission_events'],'format':'rv-copy-add-C-v1'}
    check=V.check_c(original.rv_analysis['lifecycle'],old_code,pp,cc)
    assert check['status']=='INVALID',label
    assert 'actual_C_identity_mismatch' not in str(check),label
    (mutations/(label+'.c.txt')).write_text(text);save(mutations/(label+'.check.json'),check)
    negative.append({'case':label,'kind':'actual_C_fresh_identity','violations':check['violations']})

# Same original C and candidate diagnostics survive budget/exception failures.
def rejected(label,specification,patcher=None):
    if patcher is None:
        a=compile_(f,**options,rv_shadow_storage=specification)
    else:
        with patcher:a=compile_(f,**options,rv_shadow_storage=specification)
    assert a.kernel_source==original.kernel_source
    assert {k:v for k,v in a.rv_analysis.items() if k!='shadow_storage'}==original.rv_analysis
    observed=a.rv_analysis['shadow_storage'];assert observed['status']=='SHADOW_REJECTED',label
    save(mutations/(label+'.json'),observed)
    negative.append({'case':label,'kind':'lower_fallback','counts':observed['counts'],'reason':observed['diagnostics']})

low=deepcopy(spec);low['placement']={'budget':64};rejected('low_budget',low)
for flag in ('storage_materialized','proven','execution_allowed'):
    invalid=deepcopy(spec);invalid[flag]=True;rejected('caller_'+flag,invalid)
rejected('materializer_exception',spec,patch.object(P,'materialize',side_effect=RuntimeError('injected storage failure')))
from tilelang.engine import phase
rejected('allocator_exception',spec,patch.object(phase,'AssignTPUAddresses',side_effect=RuntimeError('injected allocator failure')))

# Checkers stay usable with the materializer disabled.
with patch.object(P,'materialize',side_effect=AssertionError('checker called producer')):
    check,_,_=V.check_ir(modules[1],assigned,original.rv_analysis['lifecycle'],
         original.rv_analysis['allocation_use_index'],spec['requirements'],out['provenance'])
    assert check['status']=='VALID_UNDER_CONTRACT'
negative.append({'case':'checker_independent_of_producer','kind':'independence','status':'PASS'})

# New placements use the problem, not the source candidate's first-fit numbers.
reserved=deepcopy(spec);reserved['placement']={'reserved':[[0,128]]}
a=compile_(f,**options,rv_shadow_storage=reserved);z=a.rv_analysis['shadow_storage']
assert z['status']=='SHADOW_STORAGE_OBSERVED' and a.kernel_source==original.kernel_source
assert min(z['actual_addresses'])>=128 and z['actual_addresses']!=out['actual_addresses']
save(WORK/'reserved_observation.json',z)

# A real control request remains UNKNOWN but its finite storage routing is
# still independently materialized. No synthetic fallback or rights copied.
g=original.rv_analysis
real_spec={'program':g['lifecycle'],'plan':g['plan_preview']['candidates'][0]['plan'],
           'contract':g['capability_contract'],'context':g['verification_context'],
           'requirements':g['mapping_preview']['candidate_mappings']['candidates'][0]['storage_requirements']}
a=compile_(f,**options,rv_shadow_storage=real_spec);real_out=a.rv_analysis['shadow_storage']
assert real_out['status']=='SHADOW_STORAGE_OBSERVED',real_out['diagnostics']
assert real_out['request_check']['status']=='UNKNOWN' and real_out['real_semantic_admission']=='UNKNOWN'
assert a.kernel_source==original.kernel_source
save(WORK/'real_control_observation.json',real_out)

# Detached, repeatable output and recovery after the preceding failures.
snapshot=digest(spec)
a=compile_(f,**options,rv_shadow_storage=spec)
assert a.rv_analysis['shadow_storage']==out
save(WORK/'repeat_observation.json',a.rv_analysis['shadow_storage'])
assert digest(spec)==snapshot
z=a.rv_analysis['shadow_storage'];z['shadow_facts']['allocations'][0]['shape'][0]=999
z['candidate_rebinding']['plan']['allocations'].clear()
assert digest(spec)==snapshot and out['shadow_facts']['allocations'][0]['shape']==[4,32]
negative.append({'case':'repeat_detached_after_failures','kind':'immutability','status':'PASS'})
save(WORK/'NEGATIVES.json',negative)
save(WORK/'IDENTITY.json',IDENTITY)
save(WORK/'RESULTS.json',{'cases':cases,'compiler_calls':len(compiles),'compile_options':compiles,
                         'negative_cases':len(negative),'extra_observations':3,'production_applied':0,'async_applied':0,'H':0})
assert not IDENTITY['blocked_actions'],IDENTITY
print('PASS',len(cases),'cases;',len(negative),'negatives;',len(compiles),'compiler calls')
