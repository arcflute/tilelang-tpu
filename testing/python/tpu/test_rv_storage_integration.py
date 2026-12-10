# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Real TIR allocation/use selectors and finite storage implementation requests.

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
    compiles.append(deepcopy(kw))
    return lower(f,target='tpu -mcpu=bm1690e -tpu-programming-model=rv',runtime_only=True,runtime_mode='cmodel',
        rv_mapping_source_identity={k:IDENTITY[k] for k in ('compiler_library','compiler_sha256','tvm_library','tvm_sha256')},**kw)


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
cases=[]
bundles={}
captured=[]
original_index=E.allocation_use_index
def observe_index(original,before,after,p):
    idx=original_index(original,before,after,p)
    captured.append((original,before,after,idx))
    return idx

for label,f in [('copy_n2',make(2)),('two_live_local',separate()),('copy_n5',make(5)),('fanout',fanout()),('overwrite',overwrite())]:
    folder=WORK/label;folder.mkdir()
    off=compile_(f);explain=compile_(f,rv_taskgraph='explain')
    with patch.object(E,'allocation_use_index',side_effect=observe_index):
        artifact=compile_(f,**options)
    assert artifact.kernel_source==off.kernel_source==explain.kernel_source
    g=artifact.rv_analysis
    save(folder/'analysis.json',g)
    (folder/'input.tir').write_text(f.script());(folder/'R.c').write_text(off.kernel_source)
    for stage,ir in g['stages'].items():(folder/(stage+'.tir')).write_text(ir)
    index=g['allocation_use_index']
    print(label,'index diagnostics:',index.get('diagnostics'),flush=True)
    assert not index.get('diagnostics'),index
    modules=captured[-1][:3]
    for stage,module in zip(('input','before_address','after_address'),modules):
        (folder/(stage+'.ir.json')).write_text(tvm.ir.save_json(module))
    resolved=0
    for sites in index['task_uses'].values():
        for anchor in sites:
            for stage,module in zip(('input','before_address','after_address'),modules):
                loc=anchor['sites'][stage]
                node=E.resolve_storage_site(module,index,stage,loc)
                assert isinstance(node,tvm.tir.BufferLoad)
                resolved+=1
    p,c,ctx=(g[k] for k in ('lifecycle','capability_contract','verification_context'))
    rows=g['mapping_preview']['candidate_mappings']['candidates']
    for row in rows:
        print(label,'real:',row.get('storage_requirements',{}).get('status'),flush=True)
        assert row['storage_requirements']['status']=='DESCRIBED_NOT_MATERIALIZED'
        assert row['storage_requirements_check']['structural_status']=='MATCHED_REQUIREMENTS',row['storage_requirements_check']
    sp,sc,sctx=A.async_synthetic_projection(p,capacity=262144,budget=256,outstanding=2,
        wait_coverage='all_prior_tasks',capture_at_issue=True)
    preview=A.propose_async_plans(sp,sc,sctx)
    code=g['mapping_preview']['code_observation']
    result=B.describe_candidates(sp,sc,sctx,preview,real_origin={'program':p,'code':code},ir_index=index)
    projection={'original':{'program':p,'contract':c,'context':ctx},'projected':{'program':sp,'contract':sc,'context':sctx},
        'changed_fields':changed({'program':p,'contract':c,'context':ctx},{'program':sp,'contract':sc,'context':sctx}),
        'preview':preview,'candidate_mappings':result,'IR_index':index}
    save(folder/'synthetic.json',projection)
    for row in result['candidates']:
        print(label,row['strategy'],row.get('storage_requirements_check',{}).get('structural_status'),flush=True)
        assert row['storage_requirements']['status']=='DESCRIBED_NOT_MATERIALIZED',row
        assert row['storage_requirements_check']['structural_status']=='MATCHED_REQUIREMENTS',row['storage_requirements_check']
    if label=='overwrite':
        for row in result['candidates']:
            values=row['storage_requirements']['values']
            assert len(values)==2 and not values[0]['consumers'] and len(values[1]['consumers'])==1
    bundles[label]=(g,projection)
    cases.append({'case':label,'real_candidates':len(rows),'synthetic_candidates':len(result['candidates']),'resolved_nodes':resolved,
        'requirements':[{'strategy':x['strategy'],'values':len(x['storage_requirements']['values']),
        'uses':len(x['storage_requirements']['uses']),'slots':len(x['storage_requirements']['slots']),
        'unused':len(x['storage_requirements']['unused_local_entries'])} for x in result['candidates']]})

# A consumer resolves actual nodes in a matching IR version, rejects stale IR,
# and distinguishes distinct Vars even when both display the same name.
from rv_storage_test_cases import run_cases
negative_results=run_cases(S,bundles)
module=modules[-1]
index=captured[-1][-1]
site=next(iter(index['task_uses'].values()))[0]['sites']['after_address']
other=tvm.IRModule({gv:func.with_attr('changed_input',1) for gv,func in module.functions.items()})
try:
    E.resolve_storage_site(other,index,'after_address',site)
    raise AssertionError('stale selector accepted')
except ValueError:
    negative_results.append({'case':'live_IR_change_invalidates_selector','status':'PASS'})

ty=tvm.ir.PointerType(tvm.ir.PrimType('float16'),'shared')
v1=tvm.tir.Var('same',ty);v2=tvm.tir.Var('same',ty)
b1=tvm.tir.decl_buffer((4,32),'float16',data=v1);b2=tvm.tir.decl_buffer((4,32),'float16',data=v2)
def region(buffer,mode):
    return tvm.tir.Call('handle',tvm.ir.Op.get('tl.region'),
                       [tvm.tir.BufferLoad(buffer,[0,0]),mode,4,32])
call=tvm.tir.Evaluate(tvm.tir.call_extern('handle','tl.tpu.copy',region(b1,1),region(b2,2)))
body=tvm.tir.Allocate(v1,'float16',[4,32],tvm.tir.const(True,'bool'),
                     tvm.tir.Allocate(v2,'float16',[4,32],tvm.tir.const(True,'bool'),call))
same_names=tvm.IRModule({'names':tvm.tir.PrimFunc([],body).with_attr('global_symbol','names')})
stage,_=E._storage_stage(same_names,'input')
assert len({x['data_var'] for x in stage['allocations']})==2
assert len({x['allocation'] for x in stage['uses']})==2
save(WORK/'same_names_index.json',stage)
negative_results.append({'case':'distinct_actual_Vars_same_label','status':'PASS'})

# New diagnostic failures preserve old results and ordinary C.
f=make(2);control=compile_(f,**options)
with patch.object(S,'describe_storage_requirements',side_effect=RuntimeError('injected request failure')):
    failed=compile_(f,**options)
assert failed.kernel_source==control.kernel_source
old=deepcopy(control.rv_analysis['mapping_preview'])
new=deepcopy(failed.rv_analysis['mapping_preview'])
for report in (old,new):
    for row in report['candidate_mappings']['candidates']:
        row.pop('storage_requirements',None);row.pop('storage_requirements_check',None)
assert old==new
with patch.object(E,'allocation_use_index',side_effect=RuntimeError('injected index failure')):
    failed_index=compile_(f,**options)
assert failed_index.kernel_source==control.kernel_source
negative_results.append({'case':'new_analysis_exceptions_keep_C_and_M21','status':'PASS'})
g,x=bundles['copy_n2'];p,c,ctx=(x['projected'][k] for k in ('program','contract','context'))
snapshot=deepcopy([p,c,ctx,x['preview'],g['allocation_use_index']])
out=B.describe_candidates(p,c,ctx,x['preview'],real_origin={'program':g['lifecycle'],'code':g['mapping_preview']['code_observation']},
                         ir_index=g['allocation_use_index'])
assert out==x['candidate_mappings']
assert snapshot==[p,c,ctx,x['preview'],g['allocation_use_index']]
out['candidates'][0]['storage_requirements']['uses'][0]['IR_use']['region']=[[0,999],[0,32]]
assert snapshot==[p,c,ctx,x['preview'],g['allocation_use_index']]
negative_results.append({'case':'mapping_results_detached_and_stable','status':'PASS'})
save(WORK/'NEGATIVES.json',negative_results)

save(WORK/'RESULTS.json',{'cases':cases,'compiler_calls':len(compiles),'compile_options':compiles,'negative_cases':len(negative_results),'applied':0})
save(WORK/'IDENTITY.json',IDENTITY)
assert not IDENTITY['blocked_actions'],IDENTITY
print('PASS',len(cases))
