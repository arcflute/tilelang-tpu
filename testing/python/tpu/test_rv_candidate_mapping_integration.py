# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Real compiler entry, candidate mapping and separate literal C baselines.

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


options = {'rv_taskgraph':'explain','rv_plan_preview':'async_bounded','rv_mapping_preview':'describe'}
cases, negatives, regressions = [], [], []
for label, f in [('copy_n2',make(2)), ('two_live_local',separate())]:
    folder=WORK/label;folder.mkdir()
    off=compile_(f);explain=compile_(f,rv_taskgraph='explain')
    artifact=compile_(f,**options);g=artifact.rv_analysis
    assert artifact.kernel_source==explain.kernel_source==off.kernel_source
    (folder/'input.tir').write_text(f.script());(folder/'R.c').write_text(off.kernel_source)
    for stage,ir in g['stages'].items():(folder/(stage+'.tir')).write_text(ir)
    save(folder/'analysis.json',g)
    p,c,ctx=(g[k] for k in ('lifecycle','capability_contract','verification_context'))
    mp=g['mapping_preview'];cm=mp['candidate_mappings'];code=mp['code_observation']
    old_inputs=deepcopy(g);del old_inputs['plan_preview']
    original_mapping=B.preview_safely(old_inputs,off.kernel_source,code['producer']['identity'])
    assert original_mapping=={k:v for k,v in mp.items() if k!='candidate_mappings'}
    assert mp['check']['structural_status']=='MATCHED_SUPPORTED_C_STRUCTURE'
    assert not mp['check']['violations'],mp['check']
    assert cm['domain']=='real' and len(cm['candidates'])==len(g['plan_preview']['candidates'])==1
    row=cm['candidates'][0]
    assert row['status']=='CHECKED' and row['plan_check']['status']=='UNKNOWN',row
    assert row['mapping_check']['status']=='UNKNOWN' and not row['mapping_check']['violations']
    assert row['implementation_match']['status']=='STRUCTURE_MATCH_ONLY'
    assert cm['stopped'] and not cm['applied_to_IR']
    snapshot=deepcopy([p,c,ctx,g['plan_preview'],code])
    assert B.describe_candidates(p,c,ctx,g['plan_preview'],code,ir_index=g['allocation_use_index'])==cm
    assert snapshot==[p,c,ctx,g['plan_preview'],code]
    if label=='copy_n2':
        detached=json.loads(json.dumps([p,c,ctx,g['plan_preview'],code]))
        before=digest(detached)
        report=B.describe_candidates(*detached)
        first=next(iter(report['control_observation']['instances'].values()))
        first['iteration'][0][1]=99
        assert digest(detached)==before
        negatives.append({'case':label,'mutation':'output_iteration_alias','input_unchanged':True})
    local=[o for o in p['objects'].values() if o['space']=='LMEM']
    if label=='two_live_local':
        assert len(local)==2 and len({o['native']['address'] for o in local})==2
        assert set.intersection(*[{s['storage'] for s in t['states']} for t in p['tasks']])
        body=compile_(f,rv_taskgraph='explain',rv_body_wait_analysis='obligations',rv_model_build_identity=REVIEWED_BUILDS)
        assert body.kernel_source==off.kernel_source
        assert body.rv_analysis['body_wait_analysis']['status']=='BODY_WAIT_OBLIGATIONS'
        save(folder/'body_wait_regression.json',body.rv_analysis['body_wait_analysis'])
    else:
        assert len({o['native']['address'] for o in local})==1
    projections=[]
    for capture in (False,True):
        sp,sc,sctx=A.async_synthetic_projection(p,capacity=262144,budget=256,outstanding=2,
            wait_coverage='all_prior_tasks',capture_at_issue=capture)
        preview=A.propose_async_plans(sp,sc,sctx)
        result=B.describe_candidates(sp,sc,sctx,preview,real_origin={'program':p,'code':code})
        assert result['domain']=='synthetic' and len(result['candidates'])==3,result
        assert all(x['status']=='CHECKED' and x['plan_check']['status']=='VALID_UNDER_CONTRACT'
                   and x['mapping_check']['semantic_admission']=='SYNTHETIC_ONLY' for x in result['candidates']),result
        if capture:
            assert any(x['plan_digest']!=result['candidates'][0]['plan_digest'] for x in result['candidates'][1:])
            assert any(x['plan_check']['structural_metrics']['peak_in_flight_tasks']>1 for x in result['candidates'][1:])
        else:
            assert all(x['plan_check']['structural_metrics']['peak_in_flight_tasks']==1 for x in result['candidates'])
        projection={'original':{'program':p,'contract':c,'context':ctx},
                    'projected':{'program':sp,'contract':sc,'context':sctx},
                    'changed_fields':changed({'program':p,'contract':c,'context':ctx}, {'program':sp,'contract':sc,'context':sctx}),
                    'preview':preview,'candidate_mappings':result}
        save(folder/('synthetic_capture_'+str(capture)+'.json'),projection)
        projections.append({'capture':capture,'candidate_count':len(result['candidates']),
            'plans':[{'strategy':x['strategy'],'digest':x['plan_digest'],'metrics':x['plan_check']['structural_metrics']} for x in result['candidates']]})
    # Rebind a deliberately bad candidate receipt: real mapping strictness
    # must reject absent addresses and changed issue order semantically.
    mutations=['address','order','missing_exit','new_version','configure_order']
    if label=='two_live_local': mutations.append('borrow_other_address')
    for mutation in mutations:
        preview=deepcopy(g['plan_preview']);q=preview['candidates'][0]['plan']
        if mutation=='address':
            target=next(x for x in q['allocations'].values() if x['space']=='LMEM')
            target['native']['address']+=target['native']['alignment']
        elif mutation=='order':
            indexes=[i for i,e in enumerate(q['events']) if e['kind']=='issue']
            q['events'][indexes[0]],q['events'][indexes[1]]=q['events'][indexes[1]],q['events'][indexes[0]]
        elif mutation=='missing_exit':
            q['events']=[e for e in q['events'] if e['kind']!='wait']
        elif mutation=='new_version':
            next(x for x in q['allocations'].values() if x['space']=='LMEM')['version']=1
        elif mutation=='borrow_other_address':
            allocations=[x for x in q['allocations'].values() if x['space']=='LMEM']
            allocations[0]['native']['address']=allocations[1]['native']['address']
        else:
            index=next(i for i,e in enumerate(q['events']) if e['kind']=='configure')
            q['events'][index],q['events'][index+1]=q['events'][index+1],q['events'][index]
        preview['candidates'][0]['binding']=digest([preview['input_fingerprints'],0,preview['candidates'][0]['strategy'],q])
        result=B.describe_candidates(p,c,ctx,preview,code)
        rr=result['candidates'][0]
        if mutation in ('address','order','borrow_other_address'):
            expected='mapped_issue_order_not_actual_C' if mutation=='order' else 'candidate_address_not_in_actual_C'
            assert expected in str(rr['mapping_check']['violations']),rr
            if mutation=='borrow_other_address':
                assert any(x['status']=='NOT_THE_OBSERVED_BINDING' and x['requires_IR_binding_or_version']
                           for x in rr['binding_comparison']['operands'])
        elif mutation=='missing_exit':
            # The real wait rights are unknown: do not demand plan INVALID.
            # But omission from an actual-C implementation claim IS definite.
            assert 'actual_wrapper_wait_missing_or_duplicated' in str(rr['mapping_check']['violations']),rr
            assert rr['implementation_match']['status']=='REJECTED'
        elif mutation=='new_version':
            assert rr['implementation_match']['status']=='BINDING_NOT_OBSERVED',rr
        else:
            assert 'mapped_configuration_order_not_actual_C' in str(rr['mapping_check']['violations']),rr
        negatives.append({'case':label,'mutation':mutation,'result':result})
    # A fresh C identity cannot mask incorrect arguments.
    source=off.kernel_source.replace('rvt_dma_ld(9, 32)','rvt_dma_ld(8, 32)',1)
    assert source!=off.kernel_source
    pp=deepcopy(p);pp['scope']['code_id']='generated-C-sha256:'+raw_sha(source)
    result=inspect_c(pp,{**code,'source':source})
    assert result['violations'] and 'actual_C_identity_mismatch' not in result['violations']
    negatives.append({'case':label,'mutation':'rebound_C_wrong_register','result':result})
    cases.append({'case':label,'real_candidates':len(cm['candidates']),'synthetic':projections,'native_objects':local})

# Independently preserved literal artifacts, separate R/C0/C1 for every N.
for n in (1,2,5,8):
    f=make(n);folder=WORK/f'N{n}_W32';folder.mkdir()
    r=compile_(f)
    c0=compile_(f,rv_taskgraph='explain',rv_lowering_preview='model_loop',rv_model_build_identity=REVIEWED_BUILDS)
    c1=compile_(f,rv_taskgraph='explain',rv_lowering_preview='model_wait_elision',rv_model_build_identity=REVIEWED_BUILDS)
    assert c0.kernel_source==c1.kernel_source==r.kernel_source
    a=c0.rv_analysis['lowering_preview'];b=c1.rv_analysis['lowering_preview']
    for name,text,baseline in [('R',r.kernel_source,'reference.c'),('C0',a['candidate']['candidate_source'],'candidate.c.txt'),
                               ('C1',b['candidate']['candidate_source'],'C1.c.txt')]:
        assert text==(WORK/'baseline'/f'N{n}_W32'/baseline).read_text(),(n,name)
        (folder/(name+'.c.txt')).write_text(text)
    assert a['candidate']['validation']['structural_metrics']['peak_in_flight_tasks']==1
    assert len([e for e in a['plan']['events'] if e['kind']=='wait'])==2*n+1
    for stage,ir in c0.rv_analysis['stages'].items():(folder/(stage+'.tir')).write_text(ir)
    save(folder/'C0.json',a);save(folder/'C1.json',b)
    regressions.append({'N':n,'literal_R_C0_C1':True,'C0_waits':2*n+1,'modeled_Copy_peak':1})

f=make(2);original=compile_(f).kernel_source
for label,patcher in [('proposal_exception',patch.object(A,'propose_async_plans',side_effect=RuntimeError('injected proposal failure'))),
                      ('mapping_exception',patch.object(B,'describe_mapping',side_effect=RuntimeError('injected mapping failure'))),
                      ('candidate_exception',patch.object(B,'describe_candidates',side_effect=RuntimeError('injected candidate failure')))]:
    with patcher: artifact=compile_(f,**options)
    assert artifact.kernel_source==original
    if label=='candidate_exception':
        assert artifact.rv_analysis['mapping_preview']['status']=='MAPPING_DIAGNOSTIC'
        assert artifact.rv_analysis['mapping_preview']['candidate_mappings']['status']=='candidate_analysis_failed'
    negatives.append({'mutation':label,'analysis':artifact.rv_analysis})
for limits in ({'max_steps':1},{'max_candidates':0},{'bad':1}):
    artifact=compile_(f,**options,rv_plan_preview_limits=limits)
    assert artifact.kernel_source==original
    negatives.append({'mutation':'budget','limits':limits,'result':artifact.rv_analysis['mapping_preview']['candidate_mappings']})

save(WORK/'negatives.json',negatives)
save(WORK/'IDENTITY.json',IDENTITY)
save(WORK/'RESULTS.json',{'cases':cases,'regressions':regressions,'negative_cases':len(negatives),
    'compiler_calls':len(compiles),'compile_options':compiles,'applied':0,'native_builds':0,'SDK_builds':0,'model_device_runs':0,
    'namespaces':{k:os.readlink('/proc/self/ns/'+k) for k in ('mnt','pid','ipc','net','user')}})
assert not IDENTITY['blocked_actions'],IDENTITY
print(json.dumps({'cases':len(cases),'historical_literal_comparisons':3*len(regressions),
                  'negative_cases':len(negatives),'compiler_calls':len(compiles),'status':'PASS'}))
