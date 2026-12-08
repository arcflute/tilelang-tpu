# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Real CPU compiler, bounded C/plan counterexamples; no SDK/model execution."""
from rv_offline import setup
T,tvm,lower,WORK,IDENTITY=setup()
from copy import deepcopy
import json
from tilelang.engine.rv_contracts import digest, known
from tilelang.engine.rv_evidence import raw_sha, admit_evidence, collect_evidence
from tilelang.engine.rv_plan_verify import verify_plan
from tilelang.engine.rv_loop_check import check_loop_candidate, check_reference
from tilelang.engine.rv_model_binding import REVIEWED_BUILDS
from tilelang.engine.rv_model_contracts import CONDITIONS
from tilelang.engine.rv_model_experiment import (model_batch_budget,authorize_model_case,
    require_current_case_permission,REQUIRED_IDENTITIES,REQUIRED_ISOLATION,ENTRY_RULE)
TARGET='tpu -mcpu=bm1690e -tpu-programming-model=rv'


def make(n=1,width=32,add=False,tail=0):
    @T.prim_func
    def example(A:T.Tensor((4,width*n+tail),'float16'),B:T.Tensor((4,width*n+tail),'float16'),C:T.Tensor((4,width*n+tail),'float16')):
        with T.Kernel(1,is_cpu=True):
            x=T.alloc_shared((4,width),'float16')
            for i in T.serial(n):
                T.ppl_copy(A[0,i*width],x)
                if add:T.ppl_add(x,x,x)
                T.ppl_copy(x,C[0,i*width])
    return example.with_attr('tir.noalias',True)


def compile_(f,**kw):
    return lower(f,target=TARGET,runtime_only=True,runtime_mode='cmodel',
        rv_mapping_source_identity={k:IDENTITY[k] for k in ('compiler_library','compiler_sha256','tvm_library','tvm_sha256')},**kw)


def save(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n')
def reject(fn,label):
    try:fn()
    except (PermissionError,ValueError):return
    raise AssertionError(label)


results=[];negatives=[];plan_negatives=[]
for n,w in [(1,32),(1,64),(2,32),(5,32),(8,32)]:
    folder=WORK/f'N{n}_W{w}';folder.mkdir();f=make(n,w);base=compile_(f)
    for mode,kw in {'explain':{},'bounded':{'rv_plan_preview':'bounded'},
        'async':{'rv_plan_preview':'async_bounded'},'mapping':{'rv_mapping_preview':'describe'},
        'draft':{'rv_lowering_preview':'draft'},'model_text':{'rv_lowering_preview':'model_text','rv_model_build_identity':REVIEWED_BUILDS},
        'model_loop':{'rv_lowering_preview':'model_loop','rv_model_build_identity':REVIEWED_BUILDS}}.items():
        a=compile_(f,rv_taskgraph='explain',**kw)
        assert a.kernel_source==base.kernel_source,mode
    expected=WORK/'baseline'/f'N{n}_W{w}'/'reference.c'
    if expected.exists():assert expected.read_text()==base.kernel_source,'baseline C changed'
    pr=a.rv_analysis['lowering_preview'];save(folder/'preview.json',pr)
    assert pr['status']=='BOUND_MODEL_LOOP_TEXT',pr
    assert pr['check']['structure']=='MATCHED_BOUND_MODEL_LOOP_TEXT',pr['check']
    assert pr['reference_check']['structure']=='MATCHED_NORMAL_REFERENCE'
    (folder/'reference.c').write_text(base.kernel_source);(folder/'candidate.c.txt').write_text(pr['candidate']['candidate_source'])
    for stage,text in a.rv_analysis['stages'].items():(folder/(stage+'.tir')).write_text(text)
    p,q,c,ctx=[pr[k] for k in ('program','plan','contract','context')];v=verify_plan(p,q,c,ctx)
    assert len(p['tasks'])==2*n and len(q['events'])==6*n+1
    assert v.as_dict()['derived_serial_demand']['max_outstanding']==1
    assert v.as_dict()['host_handoff']['host_status']=='UNPROVEN'
    assert known(c['facts']['effects_complete'],c) is None
    admitted=admit_evidence(p,c,{**ctx,'verification_goal':ctx['verification_goal']},pr['evidence'],pr['reference'])
    # collect_evidence is bound before output code identity: use its explicit
    # old context separately, never pretend this stale bundle admits new facts.
    assert not admitted['grants']
    fresh_evidence=collect_evidence(p,c,ctx,code=pr['reference'])
    admitted=admit_evidence(p,c,ctx,fresh_evidence,pr['reference'])
    assert admitted['grants']['waits.all.source_reusable'] is True
    assert admitted['grants']['waits.all.device_visible'] is True
    assert 'waits.all.host_visible' not in admitted['grants']
    for i in range(n):
        load,store=p['tasks'][2*i:2*i+2]
        assert load['accesses'][1]['storage']==store['accesses'][0]['storage']
        assert load['accesses'][1]['native']['address']==0
        if n>1:assert load['iteration'][0][1]==i
    d=pr['candidate'];text=d['candidate_source'];wait='rvt_sync_i(3735928559, 0);'
    # Change actual emitted text and update ALL hashes: geometry/order checks,
    # rather than stale certificates alone, must reject these cases.
    mutations={'missing_load_wait':text.replace(wait,'',1),
        'missing_store_wait':text[:text.index(wait)+len(wait)]+text[text.index(wait)+len(wait):].replace(wait,'',1),
        'engine':text.replace('3735928559, 0','3735928559, 1',1),
        'descriptor':text.replace('rvt_gr(32,','rvt_gr(33,',1),
        'address':text.replace('.addr = 0,','.addr = 64,',1),
        'missing_issue':text.replace('rvt_dma_st(32, 8);','',1),
        'duplicate_issue':text.replace('rvt_dma_ld(9, 32);','rvt_dma_ld(9, 32); rvt_dma_ld(9, 32);',1),
        'final_drain':text[:text.rfind(wait)]+text[text.rfind(wait)+len(wait):],
        'preprocessor':text.replace(wait,'\n#if 0\n'+wait+'\n#endif\n',1),
        'stride':text.replace(f'.stride = {{{4*w*n}, {w*n}, {w*n}, 1}}',f'.stride = {{{4*w}, {w}, {w+1}, 1}}',1)}
    if n>1:
        mutations['iteration_offset']=text.replace(f'(i * {w})',f'(i * {w}+1)',1)
        mutations['missing_iteration']=text.replace(f'i < {n}',f'i < {n-1}',1)
        mutations['extra_iteration']=text.replace(f'i < {n}',f'i < {n+1}',1)
    for name,changed in mutations.items():
        assert changed!=text,name
        nd=deepcopy(d);nc=deepcopy(ctx);nd['candidate_source']=changed;nd['candidate_sha256']=raw_sha(changed)
        nd['code_identity']['candidate_C']=raw_sha(changed);nc['verification_goal']['code_identity']=deepcopy(nd['code_identity'])
        nv=verify_plan(p,q,c,nc);nd['validation']=nv.as_dict();nd['host_handoff']=nv.as_dict()['host_handoff']
        nd['inputs']=[digest(x) for x in (p,q,c,nc,pr['reference'],pr['evidence'],pr['rules'])]
        chk=check_loop_candidate(p,q,c,nc,nv,pr['reference'],pr['evidence'],pr['rules'],nd)
        assert chk['structure']!='MATCHED_BOUND_MODEL_LOOP_TEXT',(name,chk)
        negatives.append({'N':n,'width':w,'mutation':name,'status':chk['status'],'violations':chk['violations']})
    for label,change in [('no_load_wait',lambda z:z['events'].pop(2)),
        ('future_coverage',lambda z:z['events'][2]['covers'].append(p['tasks'][-1]['name'])),
        ('duplicate_task',lambda z:z['events'].insert(2,deepcopy(z['events'][1]))),
        ('bad_version',lambda z:z['bindings'][p['tasks'][1]['name']].__setitem__(0,p['tasks'][0]['accesses'][0]['storage']+'/v0'))]:
        nq=deepcopy(q);change(nq);bad=verify_plan(p,nq,c,ctx).as_dict()
        assert bad['status']=='INVALID',(label,bad)
        plan_negatives.append({'N':n,'mutation':label,'rules':sorted({x['rule'] for x in bad['violations']})})
    if n>1:
        nq=deepcopy(q);nq['events'].pop(5);bad=verify_plan(p,nq,c,ctx).as_dict()
        assert bad['status']=='INVALID' and any(x['rule']=='source_overwrite_before_release' for x in bad['violations']),bad
        plan_negatives.append({'N':n,'mutation':'store_pending_next_load','rules':sorted({x['rule'] for x in bad['violations']})})
    # Moving a wait past the consumer, even with updated coverage, is not safe.
    nq=deepcopy(q);wait_event=nq['events'].pop(2);nq['events'].insert(4,wait_event)
    assert verify_plan(p,nq,c,ctx).as_dict()['status']=='INVALID'
    # A different physical coordinate family cannot borrow the same-layout proof.
    if n>1:
        changed=deepcopy(p);local_id=changed['tasks'][2]['accesses'][1]['storage']
        for t in changed['tasks']:
            for access in t['accesses']:
                if access['storage']==local_id: access['native']['address']=64
        changed['objects'][local_id]['native']['address']=64
        assert verify_plan(changed,q,c,ctx).as_dict()['status']=='INVALID'
    # Exact model/provider scope and mode changes revoke the provider.
    for key,value in [('FORBID_CMD_EXECUTE','1'),('DUMP_CMD','1')]:
        nc=deepcopy(ctx);nc['model_execution_conditions'][key]=value
        assert verify_plan(p,q,c,nc).as_dict()['status']=='INVALID'
    forged=deepcopy(c);forged['waits']['all']['facts']['target_visible_to']['value'].append('host')
    assert verify_plan(p,q,forged,ctx).as_dict()['status']=='INVALID'
    # Distinct role admission: R is never a MATCHED_BOUND candidate.
    matrix=[{'run_id':'R0','role':'R','N':n,'width':w},{'run_id':'C0','role':'C','N':n,'width':w}]
    batch=model_batch_budget('offline-test',matrix,entries=16,kernels=16,units=112)
    for index,role in enumerate(('R','C')):
        from tilelang.engine.rv_lifecycle import original_plan
        ids={k:'a'*64 for k in REQUIRED_IDENTITIES}
        args=(p,q,c,ctx,v,pr['reference'],pr['evidence'],pr['rules'],d) if role=='C' else (p,pr['reference'])
        chk=check_loop_candidate(*args) if role=='C' else check_reference(*args)
        ids.update(candidate=d['candidate_sha256'] if role=='C' else raw_sha(pr['reference']['source']),
            reference=raw_sha(pr['reference']['source']),program=digest(p),
            plan=digest(q if role=='C' else original_plan(p)),context=digest(ctx if role=='C' else p['scope']),
            rules=digest(pr['rules']) if role=='C' else raw_sha('normal-rv-codegen-v1'),
            evidence=digest(pr['evidence'] if role=='C' else pr['reference']['producer']))
        req={'case':matrix[index],'domain':'isolated_cmodel','hardware_allowed':False,'builds':REVIEWED_BUILDS,
             'model_conditions':dict(CONDITIONS),'identities':ids,'isolation':{k:True for k in REQUIRED_ISOLATION},
             'explicit_model_authorization':True,'budget':{'batch_digest':digest(batch.as_dict()),'entry_rule':ENTRY_RULE,
                 'reserved_entries':index,'reserved_kernels':index,'reserved_units':7*index}}
        permit=authorize_model_case(req,batch=batch,inspected=chk,inspection_args=args)
        require_current_case_permission(permit,req,batch)
        for key in REQUIRED_IDENTITIES:
            nr=deepcopy(req);nr['identities'][key]='b'*64
            reject(lambda:require_current_case_permission(permit,nr,batch),'stale '+key)
        for label,change in [('role_swap',lambda z:z['case'].update(role='C' if role=='R' else 'R')),
             ('budget',lambda z:z['budget'].update(batch_digest='b'*64)),
             ('no_units',lambda z:z['budget'].update(reserved_units=106)),
             ('no_entries',lambda z:z['budget'].update(reserved_entries=16)),
             ('shape',lambda z:z['case'].update(N=99)),
             ('inconsistent_budget',lambda z:z['budget'].update(reserved_units=0,reserved_entries=1)),
             ('board',lambda z:z.update(domain='pcie'))]:
            nr=deepcopy(req);change(nr)
            reject(lambda:authorize_model_case(nr,batch=batch,inspected=chk,inspection_args=args),label)
    results.append({'N':n,'width':w,'normal_C_literal_equal':True,'baseline_compared':expected.exists(),
        'tasks':len(p['tasks']),'public_events':len(q['events']),'structure':pr['check']['structure'],
        'kernel':v.as_dict()['status'],'derived_serial_demand':v.as_dict()['derived_serial_demand'],
        'remaining_obligations':sorted({x['rule'] for x in v.as_dict()['obligations']})})
    print(results[-1],flush=True)
for f in [make(2,add=True),make(2,tail=1),make(2).with_attr('tir.noalias',False),make(9)]:
    base=compile_(f);a=compile_(f,rv_taskgraph='explain',rv_lowering_preview='model_loop',rv_model_build_identity=REVIEWED_BUILDS)
    assert a.kernel_source==base.kernel_source
    assert a.rv_analysis['lowering_preview']['status']=='lowering_not_available'
from tilelang.engine.rv_serial_lowering import check_ir_scope
f=make(2)
original=tvm.IRModule({'example':f})
def dynamic_loop(node):
    if isinstance(node,tvm.tir.For) and isinstance(node.extent,tvm.tir.IntImm) and int(node.extent)==2:
        return tvm.tir.For(node.loop_var,node.min,tvm.tir.Var('dynamic_count','int32'),node.kind,node.body)
    return None
bad_f=f.with_body(tvm.tir.stmt_functor.ir_transform(f.body,None,dynamic_loop,['tir.For']))
reject(lambda:check_ir_scope(tvm.IRModule({'example':bad_f}),original,max_iterations=8),'dynamic loop')
from tilelang.engine import rv_loop_lowering
old=rv_loop_lowering.lower_loop
rv_loop_lowering.lower_loop=lambda *_a,**_k: (_ for _ in ()).throw(ValueError('injected'))
try:
    f=make(2);base=compile_(f);a=compile_(f,rv_taskgraph='explain',rv_lowering_preview='model_loop',rv_model_build_identity=REVIEWED_BUILDS)
    assert base.kernel_source==a.kernel_source and a.rv_analysis['lowering_preview']['status']=='lowering_not_available'
finally:rv_loop_lowering.lower_loop=old
save(WORK/'results.json',{'cases':results,'C_mutations':negatives,'plan_mutations':plan_negatives,
    'unsupported_fallbacks':4,'injected_failure_fallback':True,'model_dispatch':0})
save(WORK/'identity.json',IDENTITY)
