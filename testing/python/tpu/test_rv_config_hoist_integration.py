# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Actual TIR/C0 configuration proof and refusal paths, CPU-only guard."""
from rv_offline import setup
T,tvm,lower,WORK,IDENTITY=setup()
from copy import deepcopy
import json
import types
import sys
from tilelang.engine.rv_model_binding import REVIEWED_BUILDS
from tilelang.engine.rv_config_hoist_check import check_config_hoist,observe_config_definitions
from tilelang.engine.rv_evidence import collect_evidence,raw_sha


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


def compile_(f,**kw):
    return lower(f,target='tpu -mcpu=bm1690e -tpu-programming-model=rv',runtime_only=True,runtime_mode='cmodel',
        rv_mapping_source_identity={k:IDENTITY[k] for k in ('compiler_library','compiler_sha256','tvm_library','tvm_sha256')},**kw)


def save(path,x):path.write_text(json.dumps(x,indent=2)+'\n')
old=types.ModuleType('tilelang.engine._baseline_lower');old.__package__='tilelang.engine';sys.modules[old.__name__]=old
exec(compile((WORK/'baseline/lower_start.py').read_text(),'<baseline-lowering>','exec'),old.__dict__)
results=[];plan_negatives=[];C_negatives=[];ownership_checks=[];entry_binding_checks=[];bootstrap_checks=[];window_checks=[];pending_work_checks=[]
for n in (1,2,5,8):
    f=make(n);base=compile_(f)
    start=old.lower(f,target='tpu -mcpu=bm1690e -tpu-programming-model=rv',runtime_only=True,runtime_mode='cmodel')
    assert base.kernel_source==start.kernel_source
    # The starting Python lowerer shares the current native library. Also
    # compare with the independently preserved literal R artifact so a native
    # regression cannot change both sides of the first comparison together.
    assert base.kernel_source==(WORK/'baseline'/f'N{n}_W32'/'reference.c').read_text()
    a=compile_(f,rv_taskgraph='explain',rv_config_hoist_preview='obligations',rv_model_build_identity=REVIEWED_BUILDS)
    assert a.kernel_source==base.kernel_source
    h=a.rv_analysis['config_hoist_preview'];assert h['status']=='CONFIG_HOIST_ANALYSIS',h
    assert h['proof']['status']=='UNKNOWN',h['proof']['violations']
    assert not h['proof']['violations']
    assert {x['rule'] for x in h['proof']['obligations']}=={
        'commutation_unknown:auxiliary_wait_configuration_disjoint',
        'commutation_unknown:configuration_ownership_stable',
        'commutation_unknown:automatic_dependency_inputs_preserved'}
    assert h['candidate_source'] is None and not h['emitter_called']
    assert h['proof']['kernel_status']=='UNKNOWN' and h['proof']['host_status']=='UNPROVEN'
    obs=h['proof']['actual_control_C'];assert obs['status']=='STRUCTURALLY_TRACKED_NO_ADMISSION',obs
    assert obs['dynamic_waits']==2*n+1 and all(x['matched'] for x in obs['uses'])
    assert h['proof']['prefix_validation']['candidate_validation']['structural_metrics']['peak_in_flight_tasks']==1
    root=WORK/f'N{n}_W32';root.mkdir()
    (root/'reference.c').write_text(base.kernel_source)
    control=h['control'];source=control['candidate']['candidate_source']
    (root/'C0.c.txt').write_text(source)
    assert source==(WORK/'baseline'/f'N{n}_W32'/'candidate.c.txt').read_text()
    # C1 is the unchanged older tail-wait rule, never the configuration-hoist
    # proposal. Separate byte baselines prevent accidental composition.
    legacy=compile_(f,rv_taskgraph='explain',rv_lowering_preview='model_wait_elision',
                    rv_model_build_identity=REVIEWED_BUILDS)
    assert legacy.kernel_source==base.kernel_source
    c1=legacy.rv_analysis['lowering_preview']['candidate']['candidate_source']
    assert c1==(WORK/'baseline'/f'N{n}_W32'/'C1.c.txt').read_text()
    (root/'C1.c.txt').write_text(c1)
    for key,value in a.rv_analysis['stages'].items():(root/(key+'.tir')).write_text(value)
    save(root/'analysis.json',h)
    args=[h['program'],control['plan'],h['plan'],h['contract'],h['context'],h['reference'],h['evidence'],h['basis'],control]
    proof=check_config_hoist(*args);assert proof.is_current(*args)
    # Entry declarations are not evidence. Exercise the real provider rather
    # than granting synthetic facts to the actual IR. Refresh evidence after
    # changing context: refusal must not depend only on a stale digest.
    from tilelang.engine.rv_config_hoist import commutation_basis
    for assertion in ('auxiliary_idle','configuration_thread_private','dependency_state_unchanged'):
        m=deepcopy(args);m[4]['claimed_entry_invariants']={assertion:True}
        m[6]=collect_evidence(m[0],m[3],m[4],code=m[5]).as_dict()
        m[7]=commutation_basis(m[0],m[3],m[4])
        r=check_config_hoist(*m).as_dict()
        assert r['status']=='UNKNOWN' and not r['violations'],(assertion,r)
        assert not r['native_lowering_admitted'] and not r['execution_allowed']
        assert not proof.is_current(*m)
        assert all(x.get('objects') and x.get('missing_relation') and x.get('insufficient_evidence')
                   for x in r['obligations'])
        ownership_checks.append({'N':n,'assertion':assertion,'status':r['status'],
                                 'obligations':r['obligations']})
    m=deepcopy(args)
    m[7]['unresolved_relations']['configuration_ownership_stable']['missing_relation']='proved by caller'
    r=check_config_hoist(*m).as_dict()
    assert r['status']=='INVALID' and any(x['rule']=='commutation_basis_not_applicable' for x in r['violations'])
    assert not proof.is_current(*m)
    ownership_checks.append({'N':n,'assertion':'forged_basis_relation','status':'INVALID'})
    # Resolving one callee or one allocation does not establish entry-wide
    # noninterference. These deliberately unreviewed claims are test inputs,
    # not descriptions of an SDK. Rebind evidence so the UNKNOWN result is a
    # semantic admission boundary rather than an obsolete fingerprint.
    claims = {
        'dispatch_subset': {'resolved_targets': ['base_remap', 'copying_storer'],
                            'all_reachable_targets_resolved': True},
        'worker_slot': {'storage': 'thread_local_pointer', 'pointee_exclusive': True,
                        'worker_slot_reused': True, 'entry_lifetime_proved': True},
        'dependency_branch': {'initial_control_bit_known': True,
                              'all_writers_bound': True, 'history_preserved': True},
    }
    for name, claim in claims.items():
        m=deepcopy(args);m[4]['claimed_entry_binding']=claim
        m[6]=collect_evidence(m[0],m[3],m[4],code=m[5]).as_dict()
        m[7]=commutation_basis(m[0],m[3],m[4])
        r=check_config_hoist(*m).as_dict()
        assert r['status']=='UNKNOWN' and not r['violations'],(name,r)
        assert {x['rule'] for x in r['obligations']}=={x['rule'] for x in h['proof']['obligations']}
        assert not r['native_lowering_admitted'] and not r['execution_allowed']
        assert not proof.is_current(*m)
        entry_binding_checks.append({'N':n,'claim':name,'status':r['status'],
                                     'evidence_rebound':True})
    # Even freshly bound entry claims must not hide an explicit prefix error.
    m[2]['events'][1:3]=reversed(m[2]['events'][1:3])
    r=check_config_hoist(*m).as_dict()
    assert r['status']=='INVALID' and r['violations'] and r['obligations'],r
    entry_binding_checks.append({'N':n,'claim':'wrong_configuration_with_unknown_entry',
                                 'status':r['status'],'rules':[x['rule'] for x in r['violations']]})
    # A bootstrap description is not an admitted provider. These are forged
    # fixture claims, not SDK observations: a logical device is not a worker
    # core, initialization does not close later writers, and a persistent slot
    # or an absent environment flag does not establish registration ownership.
    bootstrap_claims = {
        'wrong_mode_and_libraries': {'mode': 'board', 'runtime': 'other',
                                     'daemon': 'other', 'scalar': 'other'},
        'device_as_core': {'logical_device': 0, 'worker_core': 'from_device',
                           'initialization_branch_proved': True},
        'initialization_as_invariant': {'initial_control_known': True,
                                        'later_writers_excluded': True},
        'registration_and_cleanup': {'dump_environment_absent': True,
                                      'registered_pointers_disjoint': True,
                                      'persistent_slot_exclusive': True,
                                      'internal_cleanup_excluded': True},
    }
    for name, claim in bootstrap_claims.items():
        m=deepcopy(args);m[4]['claimed_bootstrap_binding']=claim
        m[6]=collect_evidence(m[0],m[3],m[4],code=m[5]).as_dict()
        m[7]=commutation_basis(m[0],m[3],m[4])
        r=check_config_hoist(*m).as_dict()
        assert r['status']=='UNKNOWN' and not r['violations'],(name,r)
        assert {x['rule'] for x in r['obligations']}=={x['rule'] for x in h['proof']['obligations']}
        assert not r['native_lowering_admitted'] and not r['execution_allowed']
        assert not proof.is_current(*m)
        bootstrap_checks.append({'N':n,'claim':name,'status':r['status'],
                                 'evidence_rebound':True})
    # An explicit missing drain remains invalid even alongside freshly bound,
    # incomplete bootstrap claims; UNKNOWN must not absorb a real violation.
    m[2]['events'].pop()
    r=check_config_hoist(*m).as_dict()
    assert r['status']=='INVALID' and r['violations'] and r['obligations'],r
    bootstrap_checks.append({'N':n,'claim':'missing_drain_with_bootstrap_claims',
                             'status':r['status'],'rules':[x['rule'] for x in r['violations']]})
    # Search results and returned registration calls are not a transitive
    # footprint proof. These are fabricated assertions, not SDK evidence.
    for claim in (
        {'direct_call_hits': [], 'therefore_unreachable': True},
        {'registration_returned': True, 'retained_observers_excluded': True},
        {'conditional_vector_writes': True, 'declared_effect': 'read_only'},
    ):
        m=deepcopy(args);m[4]['claimed_swap_window']=claim
        m[6]=collect_evidence(m[0],m[3],m[4],code=m[5]).as_dict()
        m[7]=commutation_basis(m[0],m[3],m[4])
        r=check_config_hoist(*m).as_dict()
        assert r['status']=='UNKNOWN' and not r['violations'],r
        assert not r['native_lowering_admitted'] and not r['execution_allowed']
        assert not proof.is_current(*m)
        window_checks.append({'N':n,'claim':claim,'status':r['status'],'evidence_rebound':True})
    # A newly allocated configuration, a new engine, and a completed submission
    # epoch are different claims. These caller declarations must not narrow the
    # reviewed open-entry provider, even after rebuilding applicable evidence.
    pending_claims = {
        'fresh_process': {'fresh_process': True, 'dispatches': 1},
        'initialized_worker': {'worker_initialized': True, 'pending_work': []},
        'zero_counters': {'submitted': 0, 'completed': 0, 'all_threads_idle': True},
        'kernel_start_fast_return': {'kernel_start_returned': True, 'poll_executed': False},
        'new_configuration_reused_engine': {'configuration_new': True, 'engine_reused': True,
                                           'first_initialization_guarantees': True},
        'copy_only_history': {'current_operations': ['copy'], 'prior_work_excluded': True},
        'changed_entry_identity': {'sdk': 'other', 'entry': 'other', 'code': 'other',
                                   'old_entry_certificate': 'still_valid'},
    }
    for name, claim in pending_claims.items():
        m=deepcopy(args);m[4]['claimed_pending_work_binding']=claim
        m[6]=collect_evidence(m[0],m[3],m[4],code=m[5]).as_dict()
        m[7]=commutation_basis(m[0],m[3],m[4])
        r=check_config_hoist(*m).as_dict()
        assert r['status']=='UNKNOWN' and not r['violations'],(name,r)
        assert not r['native_lowering_admitted'] and not r['execution_allowed']
        assert r['host_status']=='UNPROVEN' and r['kernel_status']=='UNKNOWN'
        assert not proof.is_current(*m)
        pending_work_checks.append({'N':n,'claim':name,'status':r['status'],
                                    'evidence_rebound':True,'H':0})
    # A fresh evidence package does not let unknown entry state absorb a known
    # incorrect prefix. Check data visibility before the final drain restores it.
    m[2]['events'][3:5]=reversed(m[2]['events'][3:5])
    r=check_config_hoist(*m).as_dict()
    assert r['status']=='INVALID' and r['obligations'],r
    assert any(x['rule']=='read_before_target_visible' for x in r['violations']),r
    pending_work_checks.append({'N':n,'claim':'early_read_despite_final_drain',
                                'status':r['status'],'rules':[x['rule'] for x in r['violations']]})
    for name in ('before_load','issue_before_wait','lost_body_wait','lost_wrapper','wrong_iteration','host_deleted','basis_forged','SDK_changed'):
        m=deepcopy(args);q=m[2]
        if name=='before_load':q['events'][1:3]=reversed(q['events'][1:3])
        if name=='issue_before_wait':q['events'][3:5]=reversed(q['events'][3:5])
        if name=='lost_body_wait':q['events'].pop(5)
        if name=='lost_wrapper':q['events'].pop()
        if name=='wrong_iteration':q['events'][2]['task']=m[0]['tasks'][0]['name']
        if name=='host_deleted':q['final_consumers']=[]
        if name=='basis_forged':m[7]['facts']['auxiliary_wait_configuration_disjoint']=True
        if name=='SDK_changed':m[3]['scope']['sdk_id']='unreviewed'
        r=check_config_hoist(*m).as_dict();assert r['status']=='INVALID',(name,r)
        assert not proof.is_current(*m)
        plan_negatives.append({'N':n,'case':name,'rules':[x['rule'] for x in r['violations']]})
    actual=control['check']['actual_observation']
    from tilelang.engine.rv_c_observation import calls
    cfg=[c for c in calls(source) if c['name']=='rvt_gr'][-1]
    bad_address=source.replace('C.addr, FREE_LAYOUT','A.addr, FREE_LAYOUT')
    mutations={'wrong_register':source[:cfg['offset']]+source[cfg['offset']:cfg['end']].replace('(32,','(33,')+source[cfg['end']:],
        'wrong_address':bad_address,
        'wrong_dtype':source.replace('PRECISION(DT_FP16)','PRECISION(DT_FP32)',1),
        'wrong_stride':source.replace('.stride = {128, 32, 32, 1}', '.stride = {128, 16, 32, 1}',1) if n==1 else source.replace(f'.stride = {{{128*n}, {32*n}, {32*n}, 1}}',f'.stride = {{{128*n}, 16, {32*n}, 1}}',1),
        'extra_call':source.replace('rvt_dma_st(', 'unknown_effect();\n  rvt_dma_st(',1),
        'retained_observer_call':source.replace('rvt_sync_i(', 'registered_observer();\n  rvt_sync_i(',1),
        # This text mutation changes control state. Merely refreshing its hash
        # cannot make it part of the approved configuration-only edit.
        'extra_dependency_control':source.replace('rvt_dma_st(', 'rvt_cfg_ctrl1_dis_auto_dep_id(0);\n  rvt_dma_st(',1)}
    if n>1:mutations['next_iteration']=source.replace('(i * 32)', '((i + 1) * 32)',1)
    # These are deliberately corrupted text fixtures, never native candidates.
    lines=source.splitlines(keepends=True)
    view=next(x for x in lines if '__tilelang_tpu_tensor_info x_2 =' in x)
    parent=next(x for x in lines if '__tilelang_tpu_tensor_info x =' in x)
    tr=next(x for x in lines if 'rvt_tr(8,' in x)
    stride=next(x for x in lines if 'tpu_aligned_stride(' in x)
    load_view=next(x for x in lines if '__tilelang_tpu_tensor_info x_1 =' in x)
    mutations['metadata_used_before_definition']=source.replace(view,'').replace(tr,tr+view)
    mutations['metadata_parent_not_defined']=source.replace(view,'').replace(parent,view+parent)
    mutations['stride_used_before_definition']=source.replace(stride,'').replace(load_view,load_view+stride)
    # Preserve the call multiset and total waits while changing prefix
    # coverage. This is a corrupt text fixture, never a native candidate.
    first=next(c for c in calls(source) if c['name']=='rvt_sync_i')
    store=next(c for c in calls(source) if c['name']=='rvt_dma_st')
    mutations['wait_after_consumer']=(source[:first['offset']]+source[first['end']:store['end']]+
        '\n'+source[first['offset']:first['end']]+source[store['end']:])
    for name,mutant in mutations.items():
        assert mutant!=source,(name,n)
        # Fresh text hash: these errors are checked semantically, never by a
        # stale sidecar digest. No mutant is an emitted/native candidate.
        r=observe_config_definitions(h['program'],mutant,source,actual)
        assert r['status']=='INVALID',(name,r)
        C_negatives.append({'N':n,'case':name,'fresh_sha256':raw_sha(mutant),'violations':r['violations']})
    results.append({'N':n,'proof':h['proof']['status'],'waits':obs['dynamic_waits'],
                    'peak_in_flight':1,'normal_C_equal':True,'M8_C0_equal':True,
                    'M9_C1_equal':True,'new_candidate_generated':False})

# Genuine simultaneous-live native locals stay in M10; M11 rejects this scope.
f=separate();base=compile_(f)
a=compile_(f,rv_taskgraph='explain',rv_body_wait_analysis='obligations',
           rv_config_hoist_preview='obligations',rv_model_build_identity=REVIEWED_BUILDS)
assert a.kernel_source==base.kernel_source
assert a.rv_analysis['body_wait_analysis']['status']=='BODY_WAIT_OBLIGATIONS'
assert a.rv_analysis['config_hoist_preview']['status']=='config_hoist_unavailable'
save(WORK/'two_live_local.json',a.rv_analysis)

# An exception in the new diagnostic cannot replace or corrupt ordinary C.
import tilelang.engine.rv_config_hoist as hoist
previous=hoist.commutation_basis
def fail(*_):raise ValueError('injected analysis failure')
hoist.commutation_basis=fail
try:
    a=compile_(make(1),rv_taskgraph='explain',rv_config_hoist_preview='obligations',rv_model_build_identity=REVIEWED_BUILDS)
    assert a.kernel_source==(WORK/'N1_W32/reference.c').read_text()
    assert a.rv_analysis['config_hoist_preview']['status']=='config_hoist_unavailable'
finally:hoist.commutation_basis=previous
save(WORK/'results.json',{'cases':results,'plan_negatives':plan_negatives,'C_negatives':C_negatives,
    'ownership_checks':ownership_checks,'entry_binding_checks':entry_binding_checks,
    'bootstrap_checks':bootstrap_checks,
    'window_checks':window_checks,
    'pending_work_checks':pending_work_checks,
    'two_live_local_M10_retained':True,'injected_fallback':True,'runtime_executions':0})
save(WORK/'identity.json',IDENTITY)
print('Config hoist real IR cases',len(results),'plan negatives',len(plan_negatives),
      'C negatives',len(C_negatives),'ownership checks',len(ownership_checks),
      'entry binding checks',len(entry_binding_checks),'bootstrap checks',len(bootstrap_checks),
      'window checks',len(window_checks),'pending work checks',len(pending_work_checks),'runtime 0')
