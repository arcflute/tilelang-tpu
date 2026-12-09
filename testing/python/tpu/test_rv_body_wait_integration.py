# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Real TIR/native geometry/C obligations; guarded CPU compiler only."""
from rv_offline import setup
T, tvm, lower, WORK, IDENTITY = setup()
from copy import deepcopy
import json
from tilelang.engine.rv_model_binding import REVIEWED_BUILDS
from tilelang.engine.rv_wait_constraints import check_wait_change, analysis_context, serial_analysis_plan
from tilelang.engine.rv_copy_contracts import copy_issue_contract, ISSUE_CONDITIONS
from tilelang.engine.rv_contracts import digest
from tilelang.engine.rv_evidence import raw_sha, collect_evidence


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
            x=T.alloc_shared((4,32),'float16')
            y=T.alloc_shared((4,32),'float16')
            T.ppl_copy(A[0,0],x)
            T.ppl_copy(A[0,32],y)
            T.ppl_copy(x,C[0,0])
            T.ppl_copy(y,C[0,32])
    return example.with_attr('tir.noalias',True)


def compile_(f,**kw):
    return lower(f,target='tpu -mcpu=bm1690e -tpu-programming-model=rv',runtime_only=True,runtime_mode='cmodel',
        rv_mapping_source_identity={k:IDENTITY[k] for k in ('compiler_library','compiler_sha256','tvm_library','tvm_sha256')},**kw)


def save(path,obj): path.write_text(json.dumps(obj,indent=2)+'\n')
results=[]; negatives=[]
# Starting Python lowering from an identity-checked Git blob, same pinned CPU
# library. Execute only the compiler module under the already installed guard.
import types,sys,hashlib
old=types.ModuleType('tilelang.engine._m9_lower');old.__package__='tilelang.engine'
sys.modules[old.__name__]=old
old_source=(WORK/'baseline/lower_start.py').read_text()
exec(compile(old_source,'<identity-bound-starting-lower>','exec'),old.__dict__)
for label,f in [(f'N{n}_W32',make(n)) for n in (1,2,5,8)]+[('two_live_locals',separate())]:
    base=compile_(f)
    start=old.lower(f,target='tpu -mcpu=bm1690e -tpu-programming-model=rv',runtime_only=True,runtime_mode='cmodel')
    assert start.kernel_source==base.kernel_source
    a=compile_(f,rv_taskgraph='explain',rv_body_wait_analysis='obligations',rv_model_build_identity=REVIEWED_BUILDS)
    assert a.kernel_source==base.kernel_source
    folder=WORK/label;folder.mkdir()
    (folder/'reference.c').write_text(base.kernel_source)
    for key,value in a.rv_analysis['stages'].items():(folder/(key+'.tir')).write_text(value)
    x=a.rv_analysis['body_wait_analysis'];save(folder/'analysis.json',x)
    assert x['status']=='BODY_WAIT_OBLIGATIONS',x
    reports=x['results'];serial=reports['retain_body_waits']
    assert serial['status']=='UNKNOWN' and not serial['violations'],serial['violations']
    assert serial['reference_observation']['structure']=='MATCHED_SUPPORTED_C_STRUCTURE'
    assert not serial['execution_allowed'] and serial['host_handoff']['host_status']=='UNPROVEN'
    before=WORK/'baseline'/label/'reference.c'
    if before.exists():assert before.read_text()==base.kernel_source
    if label!='two_live_locals':
        assert before.exists()
        deleted=reports['delete_body_wait_2']
        assert deleted['status']=='INVALID'
        assert any(r['rule']=='read_before_target_visible' and r['event_index'] is not None for r in deleted['violations'])
        if label!='N1_W32':
            reused=reports['delete_body_wait_5']
            assert any(r['rule']=='source_overwrite_before_release' for r in reused['violations'])
    else:
        locals_=[t['accesses'][1]['native'] for t in x['program']['tasks'][:2]]
        assert locals_[0]['address']+locals_[0]['bytes_per_lane']<=locals_[1]['address']
        assert reports['delete_body_wait_2']['status']=='UNKNOWN',reports['delete_body_wait_2']['violations']
        assert any(r['status']=='PROVED_LOCAL' and r['state']=='state:GR32' for r in reports['delete_body_wait_2']['local_relations'])
    # Only a diagnostic module is called. The checker does not call its producer.
    import tilelang.engine.rv_wait_constraints as module
    original=module.propose_change
    module.propose_change=lambda *a,**kw:(_ for _ in ()).throw(AssertionError('producer called'))
    try:
        fresh=check_wait_change(x['program'],x['baseline'],x['plans']['retain_body_waits'],x['contract'],x['context'],x['reference'],x['evidence'])
        assert fresh.as_dict()['status']=='UNKNOWN'
    finally:module.propose_change=original
    results.append({'case':label,'normal_C_literal_equal':True,
                    'statuses':{k:r['status'] for k,r in reports.items()},
                    'local_proved':sum(r['status']=='PROVED_LOCAL' for result in reports.values() for r in result['local_relations'])})
    print(results[-1],flush=True)
    if label=='N2_W32':
        for what,edit in [('SDK',lambda z:z['contract']['provider']['builds'].update(engine='0'*64)),
                          ('mode',lambda z:z['context']['model_execution_conditions'].update(FORBID_CMD_EXECUTE='1')),
                          ('board',lambda z:z['context']['scope'].update(runtime_mode='pcie')),
                          ('stale_evidence',lambda z:z['evidence'].update(program_digest='0'*64)),
                          ('self_granted',lambda z:z['contract']['facts']['configuration_read_complete_on_issue_return'].update(value=['state:any'])),
                          ('resources',lambda z:z['context']['resources']['outstanding_commands'].update(value=10000))]:
            z=deepcopy(x);edit(z)
            r=check_wait_change(z['program'],z['baseline'],z['plans']['retain_body_waits'],z['contract'],z['context'],z['reference'],z['evidence']).as_dict()
            assert r['status']=='INVALID',what
            negatives.append({'mutation':what,'rules':[r['rule'] for r in r['violations']]})
        # Freshly bind C identity/evidence so these fail on actual arguments or
        # native geometry, not merely stale hashes.
        for what,source in [('address',base.kernel_source.replace('.addr = 0,','.addr = 64,',1)),
                            ('offset',base.kernel_source.replace('(i * 32)','(i * 32 + 1)',1)),
                            ('descriptor',base.kernel_source.replace('rvt_gr(32,','rvt_gr(33,',1))]:
            assert source!=base.kernel_source
            p=deepcopy(x['program']);p['scope']['code_id']='generated-C-sha256:'+raw_sha(source)
            ctx=deepcopy(x['context']);ctx['scope']=deepcopy(p['scope']);ctx['resources']['scope']=deepcopy(p['scope']);ctx['resources']['program_digest']=digest(p)
            ref=deepcopy(x['reference']);ref['source']=source
            c=copy_issue_contract(p,ctx,REVIEWED_BUILDS);b=serial_analysis_plan(p);ctx=analysis_context(p,b,ctx,ref)
            ev=collect_evidence(p,c,ctx,code=ref).as_dict()
            r=check_wait_change(p,b,b,c,ctx,ref,ev).as_dict()
            assert r['status']=='INVALID' and r['reference_observation']['structure']!='MATCHED_SUPPORTED_C_STRUCTURE'
            assert not any('identity' in e for e in r['reference_observation']['violations']),r['reference_observation']
            negatives.append({'mutation':'rebound_'+what,'observation':r['reference_observation']})
        # New provider never broadens M9 wait equivalence or experiment routes.
        from tilelang.engine.rv_model_contracts import repeated_wait_semantics
        from tilelang.engine.rv_model_experiment import _reject_analysis_only
        for fn in (lambda:repeated_wait_semantics(x['contract'],x['context']),lambda:_reject_analysis_only(x)):
            try:fn()
            except (ValueError,PermissionError):pass
            else:raise AssertionError('analysis contract escaped into prior execution/proof domain')
        # Rehashing an invented resource contract must still fail admission.
        ctx=deepcopy(x['context'])
        ctx['resources']['outstanding_commands']={'status':'EVIDENCE_SUPPORTED','value':2,'evidence':['self-filled']}
        ctx=analysis_context(x['program'],x['baseline'],ctx,x['reference'])
        ev=collect_evidence(x['program'],x['contract'],ctx,code=x['reference']).as_dict()
        r=check_wait_change(x['program'],x['baseline'],x['baseline'],x['contract'],ctx,x['reference'],ev).as_dict()
        assert any(v['rule']=='unreviewed_real_resource:outstanding_commands' for v in r['violations'])
        negatives.append({'mutation':'rebound_self_filled_queue','rules':[r['rule'] for r in r['violations']]})
# Forced analysis failure and unsupported noalias/iteration bounds preserve C.
import tilelang.engine.rv_wait_constraints as module
saved=module.propose_change
module.propose_change=lambda *a,**kw:(_ for _ in ()).throw(ValueError('injected analysis failure'))
try:
    f=make(2);a=compile_(f);b=compile_(f,rv_taskgraph='explain',rv_body_wait_analysis='obligations',rv_model_build_identity=REVIEWED_BUILDS)
    assert a.kernel_source==b.kernel_source and b.rv_analysis['body_wait_analysis']['status']=='body_wait_analysis_unavailable'
finally:module.propose_change=saved
for f in (make(9),make(2).with_attr('tir.noalias',False)):
    a=compile_(f);b=compile_(f,rv_taskgraph='explain',rv_body_wait_analysis='obligations',rv_model_build_identity=REVIEWED_BUILDS)
    assert a.kernel_source==b.kernel_source and b.rv_analysis['body_wait_analysis']['status']=='body_wait_analysis_unavailable'
save(WORK/'results.json',{'cases':results,'negatives':negatives,'fallbacks':3,'runtime_executions':0,
    'starting_lower_sha256':hashlib.sha256(old_source.encode()).hexdigest()})
save(WORK/'identity.json',IDENTITY)
