# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Live compiler-only M25 regression plus the fixed N2 period diagnostic."""
from pathlib import Path
import runpy

# Reuse the actual compile/request/Shadow/native/C setup and its negative cases.
base = runpy.run_path(str(Path(__file__).with_name('test_rv_wait_binding_integration.py')))
WORK, save = base['WORK'], base['save']
deepcopy = base['deepcopy']
from tilelang.engine import rv_counter_period as P
from tilelang.engine.rv_contracts import digest
from tilelang.engine.rv_evidence import raw_sha
from unittest.mock import patch

checks = []
f,g,spec,artifact = base['bundles']['copy_n2']
out = artifact.rv_analysis['model_wait_binding']
reference = artifact.rv_analysis['shadow_schedule']['storage_reference']['shadow_source']
period = out['counter_period']
assert period['scope'] == 'FIRST_N2_ENTRY_NOT_INSTANTIATED', period
assert period['status'] == 'UNKNOWN' and period['coherent_period'] == 'UNKNOWN', period
assert period['independent_check']['structure'] == 'MATCHED', period
assert [w['after_issues'] for w in period['waits']] == [2,4]
assert all(c['established']=='UNKNOWN' for c in out['rule']['conditions'])
assert not out['rule']['instantiated_rights']
for label in ('copy_n1','copy_n5'):
    z=base['bundles'][label][3].rv_analysis['model_wait_binding']['counter_period']
    assert z['scope']=='OUTSIDE_FIXED_N2',z

def check(label, w, r, expected):
    # Force diagnostic producer off: saved results must be independently checked.
    with patch.object(P,'diagnose_period',side_effect=AssertionError('producer forbidden')):
        got=P.check_diagnostic(w,reference,r)
    assert got['status']==expected,(label,got)
    checks.append({'name':label,'result':got})
    save(WORK/'PERIOD_CHECKS.json',checks)

report=deepcopy(period);report.pop('independent_check')
check('real_unknown_replayed',out,report,'UNKNOWN')
mutations=[]
for name,mut in [
    ('ordinal_type',lambda r:r['issue_relations'][0].update(ordinal=True)),
    ('wrapper_type',lambda r:r['wrapper'].update(SDK_calls=True)),
    ('permission_type',lambda r:r.update(execution_allowed=0)),
    ('null_wait',lambda r:r['waits'].__setitem__(0,None)),
    ('malformed_list',lambda r:r.update(issue_relations={})),
    ('missing_wrapper',lambda r:r.pop('wrapper')),
    ('grant',lambda r:r.update(status='VALID_UNDER_CONTRACT',coherent_period='PROVED')),
    ('fake_base',lambda r:r['waits'][0].update(completion_base=0)),
    ('old_prefix',lambda r:r['waits'][1].update(covers=r['waits'][0]['covers'])),
    ('future',lambda r:r['waits'][0]['covers'].append(r['waits'][1]['covers'][-1])),
    ('wrong_cycle',lambda r:r['waits'][0].update(period='new_runtime_epoch')),
    ('greater_equal',lambda r:r['issue_relations'][0].update(post_submit_reset_predicate='GDMA>=threshold')),
    ('entry_laundering',lambda r:r['entry_relation'].update(initial_F_completion_and_pending='fresh:0')),
    ('scope_change',lambda r:r.update(scope='ANY_REUSED_MODULE')),
    ('wrong_rule',lambda r:r.update(rule='other')),
    ('stale_source',lambda r:r['source_basis'].update(rv_counter_period='0'*64)),
    ('execution',lambda r:r.update(execution_allowed=True)),
    ('missing_condition',lambda r:r.update(remaining=[])),
    ('formula_without_premise',lambda r:r['issue_relations'][0].update(condition='fresh and small')),
]:
    r=deepcopy(report);mut(r);check(name,out,r,'INVALID');mutations.append({'name':name,'report':r})
# Actual C semantic change with refreshed raw identities and report input identity.
w=deepcopy(out);w['bound_source']=w['bound_source'].replace('  rvt_sync_i(0, 0);','  rvt_sync_i(0, 1);',1)
w['bound_analysis']['lifecycle']['scope']['code_id']='generated-C-sha256:'+raw_sha(w['bound_source'])
r=deepcopy(report);r['inputs']=digest([w['real_observation'],w['live_allocated_facts'],w['bound_source'],w['rule'],w['source_identity']])
check('changed_C_rebound_hash',w,r,'INVALID')
save(WORK/'PERIOD_C_MUTATION.json',{'wait':w,'report':r})
save(WORK/'PERIOD_MUTATIONS.json',mutations)

# Refresh the diagnostic fingerprint to ensure semantic domain and IR
# constraints, rather than only its hash, reject these inputs.
input_mutations=[]
for label, mutate in [
    ('synthetic_domain',lambda w:w['real_observation']['context'].update(domain='synthetic_test')),
    ('invented_contract',lambda w:w['real_observation']['contract'].update(proven=True)),
    ('changed_live_IR',lambda w:w.update(live_after_address=w['live_after_address']+' ')),
    ('source_scope_change',lambda w:w['real_observation']['program']['scope'].update(runtime_mode='hardware')),
    ('build_change',lambda w:w['rule']['builds'].update(engine='0'*64)),
]:
    w=deepcopy(out);mutate(w)
    r=deepcopy(report);r['inputs']=digest([w['real_observation'],w['live_allocated_facts'],w['bound_source'],w['rule'],w['source_identity']])
    check(label,w,r,'INVALID')
    input_mutations.append({'name':label,'wait':w,'report':r})
save(WORK/'PERIOD_INPUT_MUTATIONS.json',input_mutations)

# Failure is confined to the new diagnostic. Conditional and ordinary text survive.
with patch.object(P,'diagnose_period',side_effect=RuntimeError('injected period checker failure')):
    failed=base['compile_'](f,**base['options'],rv_shadow_schedule=spec,
                           rv_model_wait_binding={'builds':base['REVIEWED_BUILDS']})
assert failed.kernel_source==artifact.kernel_source
assert failed.rv_analysis['model_wait_binding']['bound_source']==out['bound_source']
assert failed.rv_analysis['model_wait_binding']['counter_period']['status']=='UNKNOWN'
save(WORK/'PERIOD_FAULT.json',failed.rv_analysis['model_wait_binding']['counter_period'])
recovery=base['compile_'](f,**base['options'],rv_shadow_schedule=spec,
                         rv_model_wait_binding={'builds':base['REVIEWED_BUILDS']})
assert recovery.kernel_source==artifact.kernel_source
base['assert_shadow_unchanged'](artifact.rv_analysis['shadow_schedule'],
                               recovery.rv_analysis['shadow_schedule'],spec)
recovered=recovery.rv_analysis['model_wait_binding']
assert recovered['bound_source']==out['bound_source']
assert P.check_diagnostic(recovered,reference,recovered['counter_period'])['structure']=='MATCHED'
save(WORK/'PERIOD_SUMMARY.json',{'checks':len(checks),'lower_calls_total':len(base['compiles']),
 'new_period_fault_compiles':1,'new_period_recovery_compiles':1,'period_status':'UNKNOWN',
 'execution_allowed':False})
print('M26 PERIOD INTEGRATION PASS',len(checks),flush=True)
