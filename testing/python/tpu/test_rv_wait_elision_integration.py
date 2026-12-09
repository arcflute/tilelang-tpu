# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Actual IR/C and relative-proof counterexamples. No SDK/model execution."""
from rv_offline import setup
T,tvm,lower,WORK,IDENTITY=setup()
from copy import deepcopy
import json
from tilelang.engine.rv_contracts import digest
from tilelang.engine.rv_evidence import raw_sha, collect_evidence, admit_evidence
from tilelang.engine.rv_plan_verify import verify_plan
from tilelang.engine.rv_model_binding import REVIEWED_BUILDS
from tilelang.engine.rv_wait_elision_check import check_wait_elision, check_relative_plan, _control
from tilelang.engine.rv_model_contracts import CONDITIONS
from tilelang.engine.rv_model_experiment import (wait_comparison_budget,authorize_wait_comparison,
    require_current_wait_permission,REQUIRED_IDENTITIES,REQUIRED_ISOLATION,ENTRY_RULE)


def make(n,add=False,tail=0,noalias=True):
    @T.prim_func
    def example(A:T.Tensor((4,32*n+tail),'float16'),B:T.Tensor((4,32*n+tail),'float16'),C:T.Tensor((4,32*n+tail),'float16')):
        with T.Kernel(1,is_cpu=True):
            x=T.alloc_shared((4,32),'float16')
            for i in T.serial(n):
                T.ppl_copy(A[0,i*32],x)
                if add:T.ppl_add(x,x,x)
                T.ppl_copy(x,C[0,i*32])
    return example.with_attr('tir.noalias',noalias)


def compile_(f,**kw):
    return lower(f,target='tpu -mcpu=bm1690e -tpu-programming-model=rv',runtime_only=True,runtime_mode='cmodel',
        rv_mapping_source_identity={k:IDENTITY[k] for k in ('compiler_library','compiler_sha256','tvm_library','tvm_sha256')},**kw)


def save(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n')
def args(x):return [x[k] for k in ('baseline','plan','context','evidence','semantics','rules','candidate')]
def reject(fn):
    try:fn()
    except (ValueError,PermissionError):return
    raise AssertionError('expected rejection')


cases=[];negative=[];proof_cases=[];permission_cases=[]
for n in (1,2,5,8):
    f=make(n);base=compile_(f);folder=WORK/f'N{n}_W32';folder.mkdir()
    for mode,kw in {'explain':{},'bounded':{'rv_plan_preview':'bounded'},
        'async_bounded':{'rv_plan_preview':'async_bounded'},'mapping':{'rv_mapping_preview':'describe'},
        'draft':{'rv_lowering_preview':'draft'},'model_text':{'rv_lowering_preview':'model_text'},
        'model_loop':{'rv_lowering_preview':'model_loop'},
        'model_wait_elision':{'rv_lowering_preview':'model_wait_elision'}}.items():
        a=compile_(f,rv_taskgraph='explain',rv_model_build_identity=REVIEWED_BUILDS,**kw)
        assert a.kernel_source==base.kernel_source,mode
    expected=WORK/'baseline'/folder.name/'reference.c'
    assert expected.is_file() and expected.read_text()==base.kernel_source
    x=a.rv_analysis['lowering_preview'];save(folder/'preview.json',x)
    assert x['status']=='BOUND_MODEL_WAIT_ELIDED_TEXT',x
    b=x['baseline'];p,c=b['program'],b['contract'];q=x['plan'];ctx=x['context'];d=x['candidate'];s=x['semantics']
    chk=check_wait_elision(*args(x));assert chk['structure']=='MATCHED_WAIT_ELIDED_MODEL_TEXT',chk
    assert chk['local_proof']['status']=='PROVED_RELATIVE_MODEL' and chk['kernel_validation']=='UNKNOWN'
    assert chk['host_handoff']['host_status']=='UNPROVEN' and not chk['execution_allowed']
    assert chk['local_proof']['waits_before']==2*n+1 and chk['local_proof']['waits_after']==2*n
    assert x['evidence_admission']['grants']['waits.all.source_reusable'] is True
    assert not x['evidence_admission']['violations'] and 'waits.all.host_visible' not in x['evidence_admission']['grants']
    assert (WORK/'baseline'/folder.name/'candidate.c.txt').read_text()==b['candidate']['candidate_source']
    (folder/'reference.c').write_text(base.kernel_source)
    (folder/'C0.c.txt').write_text(b['candidate']['candidate_source']);(folder/'C1.c.txt').write_text(d['candidate_source'])
    for k,text in a.rv_analysis['stages'].items():(folder/(k+'.tir')).write_text(text)
    # Output code/evidence/context are rebound together; stale hashes alone
    # must not be the reason these actual-C violations are caught.
    text=d['candidate_source'];wait='rvt_sync_i(3735928559, 0);'
    mutants={'load_wait':text.replace(wait,'',1),
        'store_wait':text[:text.index(wait)+len(wait)]+text[text.index(wait)+len(wait):].replace(wait,'',1),
        'late_wait':text.replace(wait,'',1).replace('rvt_dma_st(32, 8);','rvt_dma_st(32, 8);\n'+wait,1),
        'engine':text.replace('3735928559, 0','3735928559, 1',1),
        'tag':text.replace('3735928559','0',1),
        'descriptor':text.replace('rvt_gr(32,','rvt_gr(33,',1),
        'address':text.replace('.addr = 0,','.addr = 64,',1),
        'extra_configuration':text.replace('  return 0;','  rvt_cfg_lanemask(1);\n  return 0;'),
        'extra_command':text.replace('  return 0;','  rvt_dma_st(32, 8);\n  return 0;'),
        'unknown_call':text.replace('  return 0;','  unknown_call();\n  return 0;'),
        'missing_issue':text.replace('rvt_dma_st(32, 8);','',1),
        'duplicate_issue':text.replace('rvt_dma_st(32, 8);','rvt_dma_st(32, 8); rvt_dma_st(32, 8);',1),
        'conditional_wait':text.replace(wait,'if (0) { '+wait+' }',1)}
    if n>1:mutants.update(zero_trip=text.replace(f'i < {n}','i < 0'),
        offset=text.replace('(i * 32)','(i * 32 + 1)',1),stride=text.replace(f'.stride = {{{128*n}, {32*n}, {32*n}, 1}}', '.stride = {128, 32, 32, 1}',1))
    for label,changed in mutants.items():
        assert changed!=text,label
        z=deepcopy(x);z['candidate']['candidate_source']=changed;z['candidate']['candidate_sha256']=raw_sha(changed)
        z['candidate']['code_identity']['candidate_C']=raw_sha(changed)
        z['context']['verification_goal']['code_identity']=deepcopy(z['candidate']['code_identity'])
        z['evidence']=collect_evidence(p,c,z['context'],code=dict(b['reference'],source=changed)).as_dict()
        v=verify_plan(p,q,c,z['context']);z['candidate']['validation']=v.as_dict();z['candidate']['host_handoff']=v.as_dict()['host_handoff']
        z['candidate']['inputs']=[digest(y) for y in args(z)[:-1]]
        bad=check_wait_elision(*args(z));assert bad['structure']!='MATCHED_WAIT_ELIDED_MODEL_TEXT',label
        negative.append({'N':n,'mutation':label,'violations':bad['violations']})
    for label,edit in [('missing_load_wait',lambda qq:qq['events'].pop(2)),
        ('missing_store_wait',lambda qq:qq['events'].pop(5)),
        ('coverage_future',lambda qq:qq['events'][2]['covers'].append(p['tasks'][-1]['name'])),
        ('coverage_omits_output',lambda qq:qq['events'][-1]['covers'].pop()),
        ('changed_wait_class',lambda qq:qq['events'][-1].update(rule='tiu')),
        ('extra_configuration',lambda qq:qq['events'].append({'kind':'configure','task':p['tasks'][0]['name']})),
        ('extra_issue',lambda qq:qq['events'].append({'kind':'issue','task':p['tasks'][0]['name']})),
        ('unknown_event',lambda qq:qq['events'].append({'kind':'unknown_call'}))]:
        qq=deepcopy(q);edit(qq);bad=check_relative_plan(b,qq,ctx,s)
        assert bad['status']=='NOT_PROVED',label
        proof_cases.append({'N':n,'mutation':label,'violations':bad['violations']})
    for effect,value in [('counter_reset',True),('command_submission',True),('tag_read_or_write',True),
                         ('vsdma','unknown'),('temporary_allocation','unknown')]:
        ss=deepcopy(s);ss['wait_effects'][effect]=value
        assert check_relative_plan(b,q,ctx,ss)['status']=='NOT_PROVED'
    for field in ('execution_complete','source_reusable','configuration_reusable'):
        bb=deepcopy(b);bb['contract']['waits']['all']['facts'][field]['value']=None
        assert check_relative_plan(bb,q,ctx,s)['status']=='NOT_PROVED'
    for key,value in [('FORBID_CMD_EXECUTE','1'),('DUMP_CMD','0')]:
        cc=deepcopy(ctx);cc['model_execution_conditions'][key]=value
        assert check_relative_plan(b,q,cc,s)['status']=='NOT_PROVED'
    for mutation in ('old_evidence','host_handoff','context','rules','sdk', 'binding', 'unbound'):
        z=deepcopy(x)
        if mutation=='old_evidence':z['evidence']=b['evidence']
        if mutation=='host_handoff':z['candidate']['host_handoff']=None
        if mutation=='context':z['context']['verification_goal']['code_identity']['candidate_C']='0'*64
        if mutation=='rules':z['rules']['version']='caller-rule'
        if mutation=='sdk':z['semantics']['implementation_basis']['builds']['engine']='0'*64
        if mutation=='binding':
            next(e for e in z['candidate']['native_events'] if e['kind']=='candidate_wait')['binding']='HARDWARE'
        if mutation=='unbound':z['candidate']['parameters_bound']=False
        assert check_wait_elision(*args(z))['status']=='INVALID'
    # Checker independence: make the producer unusable after generation.
    import tilelang.engine.rv_wait_elision as producer
    saved=producer.propose_tail_elision;producer.propose_tail_elision=lambda *_:(_ for _ in ()).throw(AssertionError('producer called'))
    try:assert check_wait_elision(*args(x))['structure']=='MATCHED_WAIT_ELIDED_MODEL_TEXT'
    finally:producer.propose_tail_elision=saved
    # Separate C0/C1 permits; never normal-reference R or a fallback C0 as C1.
    matrix=[{'run_id':role,'role':role,'N':n,'width':32} for role in ('C0','C1')]
    batch=wait_comparison_budget('offline',matrix,entries=8,kernels=8,units=56)
    for i,role in enumerate(('C0','C1')):
        inspection_args=(b,) if role=='C0' else tuple(args(x))
        inspected=_control(b)[0] if role=='C0' else chk
        plan=b['plan'] if role=='C0' else q;context=b['context'] if role=='C0' else ctx
        rule=b['rules'] if role=='C0' else x['rules'];ev=b['relative_input_evidence'] if role=='C0' else x['evidence']
        source=b['candidate']['candidate_source'] if role=='C0' else d['candidate_source']
        ids={k:'a'*64 for k in REQUIRED_IDENTITIES}
        ids.update(candidate=raw_sha(source),reference=raw_sha(b['reference']['source']),program=digest(p),
            plan=digest(plan),context=digest(context),rules=digest(rule),evidence=digest(ev))
        req={'case':matrix[i],'domain':'isolated_cmodel','hardware_allowed':False,'builds':REVIEWED_BUILDS,
             'model_conditions':dict(CONDITIONS),'identities':ids,'isolation':{k:True for k in REQUIRED_ISOLATION},
             'explicit_model_authorization':True,'budget':{'batch_digest':digest(batch.as_dict()),'entry_rule':ENTRY_RULE,
             'reserved_entries':i,'reserved_kernels':i,'reserved_units':i*7}}
        permit=authorize_wait_comparison(req,batch=batch,inspected=inspected,inspection_args=inspection_args)
        require_current_wait_permission(permit,req,batch)
        for k in REQUIRED_IDENTITIES:
            nr=deepcopy(req);nr['identities'][k]='b'*64;reject(lambda:require_current_wait_permission(permit,nr,batch))
        nr=deepcopy(req);nr['budget']['reserved_units']=56
        reject(lambda:authorize_wait_comparison(nr,batch=batch,inspected=inspected,inspection_args=inspection_args))
        nr=deepcopy(req);nr['case']['role']='R'
        reject(lambda:authorize_wait_comparison(nr,batch=batch,inspected=inspected,inspection_args=inspection_args))
        permission_cases.append({'N':n,'role':role,'identity_and_budget_negatives_pass':True})
    cases.append({'N':n,'normal_C_literal_equal':True,'control_C_literal_equal_to_M8':True,
        'waits_C0':2*n+1,'waits_C1':2*n,'local_proof':chk['local_proof']['status'],
        'kernel':chk['kernel_validation'],'host':chk['host_handoff']['host_status']})
    print(cases[-1],flush=True)
for f in (make(2,add=True),make(2,tail=1),make(2,noalias=False),make(9)):
    a=compile_(f);b=compile_(f,rv_taskgraph='explain',rv_lowering_preview='model_wait_elision',rv_model_build_identity=REVIEWED_BUILDS)
    assert a.kernel_source==b.kernel_source and b.rv_analysis['lowering_preview']['status']=='wait_elision_refused'
import tilelang.engine.rv_wait_elision as producer
saved=producer.propose_tail_elision;producer.propose_tail_elision=lambda *_:(_ for _ in ()).throw(ValueError('injected'))
try:
    f=make(2);a=compile_(f);b=compile_(f,rv_taskgraph='explain',rv_lowering_preview='model_wait_elision',rv_model_build_identity=REVIEWED_BUILDS)
    assert a.kernel_source==b.kernel_source and b.rv_analysis['lowering_preview']['status']=='wait_elision_refused'
    assert b.rv_analysis['lowering_preview']['baseline']['status']=='BOUND_MODEL_LOOP_TEXT'
finally:producer.propose_tail_elision=saved
save(WORK/'results.json',{'cases':cases,'C_negatives':negative,'plan_negatives':proof_cases,
    'permission_cases':permission_cases,'unsupported_fallbacks':4,'injected_fallback':True,'model_dispatches':0})
save(WORK/'identity.json',IDENTITY)
