# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""CPU only: real Copy IR -> native model text; no SDK import or execution."""
from rv_offline import setup
T,tvm,lower,WORK,IDENTITY=setup()
from copy import deepcopy
import json
from tilelang.engine.rv_serial_lowering import QuarantinedRVCandidate
from tilelang.engine.rv_model_binding import (REVIEWED_BUILDS, admit_private_build,
    export_private_build, MODEL_GUARD)
from tilelang.engine.rv_lowering_check import check_candidate
from tilelang.engine.rv_plan_verify import verify_plan
from tilelang.engine.rv_contracts import digest
from tilelang.engine.rv_evidence import raw_sha
TARGET='tpu -mcpu=bm1690e -tpu-programming-model=rv'

def make(width=32,n=1,add=False):
    @T.prim_func
    def example(A:T.Tensor((4,width*n),'float16'),B:T.Tensor((4,width*n),'float16'),C:T.Tensor((4,width*n),'float16')):
        with T.Kernel(1,is_cpu=True):
            x=T.alloc_shared((4,width),'float16')
            for i in T.serial(n):
                T.ppl_copy(A[0,i*width],x)
                if add: T.ppl_add(x,x,x)
                T.ppl_copy(x,C[0,i*width])
    return example.with_attr('tir.noalias',True)

def compile_(f,**kw):
    return lower(f,target=TARGET,runtime_only=True,runtime_mode='cmodel',
                 rv_mapping_source_identity={k:IDENTITY[k] for k in ('compiler_library','compiler_sha256','tvm_library','tvm_sha256')},**kw)

def save(p,x): p.write_text(json.dumps(x,indent=2)+'\n')
results=[];neg=[]
for w in (32,64):
    folder=WORK/str(w);folder.mkdir()
    f=make(w);base=compile_(f)
    for mode,opts in {'explain':{},'bounded':{'rv_plan_preview':'bounded'},
        'async_bounded':{'rv_plan_preview':'async_bounded'},'mapping':{'rv_mapping_preview':'describe'},
        'draft':{'rv_lowering_preview':'draft'},'model_text':{'rv_lowering_preview':'model_text','rv_model_build_identity':REVIEWED_BUILDS}}.items():
        a=compile_(f,rv_taskgraph='explain',**opts)
        assert a.kernel_source==base.kernel_source,mode
    pr=a.rv_analysis['lowering_preview'];save(folder/'preview.json',pr)
    assert pr['status']=='BOUND_MODEL_TEXT',pr
    d=pr['candidate'];assert pr['check']['structure']=='MATCHED_BOUND_MODEL_TEXT',pr['check']
    assert pr['check']['status']=='UNKNOWN' and not pr['check']['execution_allowed']
    assert d['validation']['status']=='UNKNOWN' and d['host_handoff']['host_status']=='UNPROVEN'
    (folder/'reference.c').write_text(base.kernel_source);(folder/'candidate.c.txt').write_text(d['candidate_source'])
    for stage,text in a.rv_analysis['stages'].items(): (folder/(stage+'.tir')).write_text(text)
    p,q,c,ctx=[pr[k] for k in ('program','plan','contract','context')];v=verify_plan(p,q,c,ctx)
    args=(p,q,c,ctx,v,pr['reference'],pr['evidence'],pr['rules'],d)
    candidate=QuarantinedRVCandidate(json.dumps(d));kw={'inputs_digest':digest(pr['check']['input_fingerprints']),
        'toolchain_sha256':'a'*64,'purpose':'model_library','inspection_args':args}
    permit=admit_private_build(candidate,pr['check'],**kw)
    assert export_private_build(candidate,pr['check'],permit,**kw)['source']==d['candidate_source']
    for field in ('toolchain_sha256','purpose','inputs_digest'):
        changed=deepcopy(kw);changed['inspection_args']=args
        changed[field]='b'*64 if field!='purpose' else 'static_cross_inspection'
        try:export_private_build(candidate,pr['check'],permit,**changed)
        except PermissionError:pass
        else:raise AssertionError('stale build admission')
    text=d['candidate_source'];wait='  rvt_sync_i(3735928559, 0);\n'
    mutations={'missing_wait':text.replace(wait,'',1),'late_wait':text.replace(wait,'',1).replace('  rvt_dma_st(32, 8);\n','  rvt_dma_st(32, 8);\n'+wait),
        'engine':text.replace('3735928559, 0','3735928559, 1',1),'tag_width':text.replace('3735928559','4294967296',1),
        'tag_zero':text.replace('3735928559','0',1),'descriptor':text.replace('rvt_gr(32,','rvt_gr(33,',1),
        'address':text.replace('.addr = 0,','.addr = 64,',1),'no_final_drain':text.replace('\nrvt_sync_i(3735928559, 0);\n','\n'),
        'extra_op':text.replace(wait,wait+'  unknown_call();\n',1),'preprocessor':text.replace(wait,'#if 0\n'+wait+'#endif\n',1)}
    # Fresh hashes/certificates cannot disguise parameter/position mutations.
    for name,changed in mutations.items():
        assert changed!=text,name
        nd=deepcopy(d);nc=deepcopy(ctx);nd['candidate_source']=changed;nd['candidate_sha256']=raw_sha(changed)
        nd['code_identity']['candidate_C']=raw_sha(changed);nc['verification_goal']['code_identity']=deepcopy(nd['code_identity'])
        nv=verify_plan(p,q,c,nc);nd['validation']=nv.as_dict();nd['host_handoff']=nv.as_dict()['host_handoff']
        nd['inputs']=[digest(x) for x in (p,q,c,nc,pr['reference'],pr['evidence'],pr['rules'])]
        checked=check_candidate(p,q,c,nc,nv,pr['reference'],pr['evidence'],pr['rules'],nd)
        assert checked['structure']!='MATCHED_BOUND_MODEL_TEXT',(name,checked)
        neg.append({'width':w,'name':name,'status':checked['status'],'violations':checked['violations']})
    from tilelang.engine.rv_model_experiment import (REQUIRED_IDENTITIES, REQUIRED_ISOLATION,
        ENTRY_RULE, ENTRY_UPPER_BOUND, authorize_model_experiment, require_current_permission)
    # Synthetic isolation records test the admission logic only. No model loads.
    ids={k:'a'*64 for k in REQUIRED_IDENTITIES}
    ids.update(candidate=d['candidate_sha256'],reference=d['code_identity']['reference_C'],
               rules=digest(pr['rules']),plan=digest(q),program=digest(p),context=digest(ctx),evidence=digest(pr['evidence']))
    req={'domain':'isolated_cmodel','hardware_allowed':False,'builds':deepcopy(REVIEWED_BUILDS),
         'identities':ids,'isolation':{k:True for k in REQUIRED_ISOLATION},'explicit_model_authorization':True,
         'budget':{'entry_rule':ENTRY_RULE,'entry_upper_bound':ENTRY_UPPER_BOUND,'remaining':8,
                   'scope':'whole_entry_including_hidden_submissions'}}
    permission=authorize_model_experiment(req,inspected_candidate=pr['check'],inspection_args=args)
    assert not permission.as_dict()['hardware_allowed'] and not permission.as_dict()['full_chain_ready']
    assert permission.as_dict()['kernel_semantics']=='UNKNOWN'
    # A JSON round trip must not reject a valid immutable certificate.
    authorize_model_experiment(json.loads(json.dumps(req)),inspected_candidate=json.loads(json.dumps(pr['check'])),inspection_args=args)
    for key in REQUIRED_IDENTITIES:
        changed=deepcopy(req);changed['identities'][key]='b'*64
        try:require_current_permission(permission,changed)
        except PermissionError:pass
        else:raise AssertionError('stale execution permission: '+key)
    for label,change in [('hardware',lambda r:r.update(domain='pcie')),
          ('budget',lambda r:r['budget'].update(entry_upper_bound=1)),
          ('no_budget',lambda r:r['budget'].update(remaining=6)),
          ('incomplete_isolation',lambda r:r['isolation'].update(private_devices=False))]:
        changed=deepcopy(req);change(changed)
        try:authorize_model_experiment(changed,inspected_candidate=pr['check'],inspection_args=args)
        except (PermissionError,ValueError):pass
        else:raise AssertionError(label)
    bad_args=list(args);bad_args[-1]=deepcopy(d);bad_args[-1]['host_handoff']['outputs']=[]
    try:authorize_model_experiment(req,inspected_candidate=pr['check'],inspection_args=bad_args)
    except PermissionError:pass
    else:raise AssertionError('changed handoff accepted')
    results.append({'width':w,'reference':raw_sha(base.kernel_source),'candidate':d['candidate_sha256'],
                    'structure':pr['check']['structure'],'kernel':d['validation']['status'],'host':'UNPROVEN','all_modes_literal_equal':True})
for f,builds in [(make(add=True),REVIEWED_BUILDS),(make(n=2),REVIEWED_BUILDS),(make(),{}),(make().with_attr('tir.noalias',False),REVIEWED_BUILDS)]:
    a=compile_(f,rv_taskgraph='explain',rv_lowering_preview='model_text',rv_model_build_identity=builds)
    assert a.kernel_source==compile_(f).kernel_source
    assert a.rv_analysis['lowering_preview']['status']=='lowering_not_available'
# New-entry analysis failure preserves the ordinary C too.
from tilelang.engine import rv_serial_lowering as lowering_module
original_lower=lowering_module.lower_bound_model_text
f=make();normal=compile_(f)
lowering_module.lower_bound_model_text=lambda *_a,**_kw: (_ for _ in ()).throw(RuntimeError('injected bound emitter failure'))
try:
    failed=compile_(f,rv_taskgraph='explain',rv_lowering_preview='model_text',rv_model_build_identity=REVIEWED_BUILDS)
    assert failed.kernel_source==normal.kernel_source
    assert failed.rv_analysis['lowering_preview']['status']=='lowering_not_available'
finally:lowering_module.lower_bound_model_text=original_lower
save(WORK/'results.json',{'cases':results,'negatives':neg,'unsupported_fallbacks':4,'injected_failure_preserves_C':True,'model_dispatch':0})
save(WORK/'identity.json',IDENTITY)
print(json.dumps(results))
