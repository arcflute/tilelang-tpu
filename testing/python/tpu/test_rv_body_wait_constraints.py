# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Prefix counterexamples; standard library only, no runtime/SDK imports."""
import importlib
from copy import deepcopy
import unittest
from test_rv_plan_verify import prepare, task, access, A, C, V

W=importlib.import_module('_rv_plan_unit.rv_wait_constraints')
E=importlib.import_module('_rv_plan_unit.rv_evidence')


def fixture(tasks):
    p,_,c,ctx=prepare(tasks)
    b=W.serial_analysis_plan(p)
    ctx['synthetic_wait_effects']='rights_only'
    ref={'source':'synthetic fixture; no actual C claim','producer':{'fixture':1}}
    ctx=W.analysis_context(p,b,ctx,ref)
    ev=E.collect_evidence(p,c,ctx,code=ref).as_dict()
    return [p,b,deepcopy(b),c,ctx,ref,ev]


def check(a):return W.check_wait_change(*a).as_dict()
def rules(r):return {x['rule'] for x in r['violations']+r['obligations']}
def evidence(a):a[-1]=E.collect_evidence(a[0],a[3],a[4],code=a[5]).as_dict()
def cut(a,index):a[2]=W.propose_change(a[1],remove_wait=index)


class BodyWaitTests(unittest.TestCase):
    def test_independent_storage_positive_and_snapshot_invalidation(self):
        a=fixture([task('x',[access('x',2,0)]),task('y',[access('y',2,128)])])
        cut(a,1)
        result=W.check_wait_change(*a)
        self.assertEqual(result.as_dict()['status'],'VALID_UNDER_CONTRACT')
        self.assertEqual(result.as_dict()['candidate_validation']['structural_metrics']['peak_in_flight_tasks'],2)
        self.assertTrue(result.is_current(*a))
        for index in range(len(a)):
            changed=deepcopy(a);changed[index]['mutation']='stale'
            self.assertFalse(result.is_current(*changed))

    def test_raw_prefix_even_with_same_final_completion(self):
        a=fixture([task('w',[access('x',2)]),task('r',[access('x',1)])])
        cut(a,1);r=check(a)
        self.assertEqual(r['status'],'INVALID')
        rows=[v for v in r['violations'] if v['rule']=='read_before_target_visible']
        self.assertEqual(rows[0]['event_index'],1)
        final=r['candidate_validation']['lifecycle_events'][-1]
        self.assertTrue(all(x['done'] for x in final['tasks']))

    def test_configuration_read_finished_is_not_source_release(self):
        a=fixture([task('w',[access('x',2)],state='state:GR32'),
                   task('r',[access('x',1)],state='state:GR32'),
                   task('overwrite',[access('x',2)],state='state:GR32')])
        a[3]['facts']['configuration_read_complete_on_issue_return']=C.fact(['state:GR32'],'SYNTHETIC',['test only'])
        evidence(a);cut(a,5);r=check(a)
        self.assertIn('source_overwrite_before_release',rules(r))
        self.assertNotIn('configuration_overwritten_in_flight',rules(r))
        self.assertTrue(any(x['status']=='PROVED_LOCAL' for x in r['local_relations']))

    def test_shared_configuration_and_disjoint_data(self):
        a=fixture([task('x',[access('x',2)],state='state:GR32'),
                   task('y',[access('y',2,128)],state='state:GR32')])
        cut(a,2);self.assertIn('configuration_overwritten_in_flight',rules(check(a)))
        a[3]['facts']['configuration_capture_at_issue']=C.fact(None)
        evidence(a);r=check(a)
        self.assertEqual(r['status'],'UNKNOWN')
        self.assertIn('configuration_overwritten_in_flight',rules(r))

    def test_physical_alias_partial_padding_and_unknown_geometry(self):
        for address in (0,32):
            a=fixture([task('a',[access('a',2,0)]),task('b',[access('b',2,address)])])
            cut(a,1);self.assertIn('target_overwrite_in_flight',rules(check(a)))
            self.assertEqual(check(a)['status'],'INVALID')
        a=fixture([task('a',[access('a',2,0,region=((0,1),))]),
                   task('b',[access('b',2,32,region=((0,1),))])])
        cut(a,1);self.assertIn('target_overwrite_in_flight',rules(check(a)))

    def test_one_consumer_wait_does_not_release_other_consumer(self):
        a=fixture([task('w',[access('x',2)]),task('r0',[access('x',1)]),
                   task('r1',[access('x',1)]),task('overwrite',[access('x',2)])])
        cut(a,5);r=check(a)
        self.assertIn('source_overwrite_before_release',rules(r))
        row=next(x for x in r['violations'] if x['rule']=='source_overwrite_before_release')
        self.assertIn('r1',row['tasks'])

    def test_unknown_effects_not_erased_by_completion_or_invalid(self):
        a=fixture([task('w',[access('x',2)],unknown=('scratch unknown',)),task('r',[access('x',1)])])
        self.assertIn('unknown_semantic_effect',rules(check(a)))
        cut(a,1);r=check(a)
        self.assertEqual(r['status'],'INVALID')
        self.assertTrue(r['obligations'])
        self.assertIn('read_before_target_visible',rules(r))

    def test_final_drain_and_host_consumers_cannot_be_deleted(self):
        a=fixture([task('a',[access('a',2)])])
        a[2]['events']=[e for e in a[2]['events'] if e['kind']!='wait']
        self.assertIn('completion_not_established',rules(check(a)))
        a=fixture([task('a',[access('a',2)])]);a[2]['final_consumers']=[]
        self.assertIn('wait_change_modified_non_event_plan',rules(check(a)))

    def test_candidate_cannot_relax_storage_resources_or_distances(self):
        for mutation in ('allocation','dependency','resources','reserved'):
            a=fixture([task('w',[access('x',2)],iteration=(('i',0),)),task('r',[access('x',1)],iteration=(('i',1),))])
            if mutation=='allocation':next(iter(a[2]['allocations'].values()))['native']['address']=128
            if mutation=='dependency':a[2]['dependencies']=[]
            if mutation=='resources':a[4]['resources']['outstanding_commands']['value']=1000
            if mutation=='reserved':a[4]['resources']['reserved_per_lane']['value']=[[0,64]]
            evidence(a);self.assertEqual(check(a)['status'],'INVALID',mutation)

    def test_bad_wait_coverage_is_not_a_completion(self):
        for covers in (['future'],[],['w','r']):
            a=fixture([task('w',[access('x',2)]),task('r',[access('x',1)])])
            a[3]['waits']['all']['coverage']='all_prior_tasks';evidence(a)
            a[2]['events'][1]['covers']=covers
            self.assertEqual(check(a)['status'],'INVALID')

    def test_unsupported_event_wait_effect_and_stale_evidence(self):
        a=fixture([task('a',[access('a',2)]),task('b',[access('b',2,128)])])
        cut(a,1);a[4].pop('synthetic_wait_effects');evidence(a)
        self.assertIn('wait_independent_effects_unknown',rules(check(a)))
        a[2]['events'].insert(1,{'kind':'unknown_call'})
        self.assertEqual(check(a)['status'],'INVALID')
        a=fixture([task('a',[access('a',2)])]);a[-1]['program_digest']='0'*64
        self.assertEqual(check(a)['status'],'INVALID')

    def test_old_serial_rule_is_not_disabled(self):
        a=fixture([task('a',[access('a',2)]),task('b',[access('b',2,128)])])
        cut(a,1)
        ctx=deepcopy(a[4]);ctx['verification_goal']['serial_original_storage']=True
        old=V.verify_plan(a[0],a[2],a[3],ctx).as_dict()
        self.assertIn('serial_scope_predecessor_not_complete',rules(old))
        self.assertEqual(check(a)['status'],'VALID_UNDER_CONTRACT')

    def test_execution_wait_does_not_finish_unknown_configuration_read(self):
        a=fixture([task('a',[access('a',2)],state='state:GR32'),
                   task('b',[access('b',2,128)],state='state:GR32')])
        a[3]['waits']['all']['facts']['configuration_reusable']=C.fact(None)
        evidence(a);r=check(a)
        self.assertEqual(r['status'],'UNKNOWN')
        self.assertTrue(any(x['status']=='UNKNOWN' and x['state']=='state:GR32' for x in r['local_relations']))
        self.assertIn('configuration_overwritten_in_flight',rules(r))

    def test_every_experiment_entry_rejects_analysis_contract(self):
        M=importlib.import_module('_rv_plan_unit.rv_model_experiment')
        args=({'analysis_only':True},)
        with self.assertRaises(PermissionError):M.authorize_model_experiment({},inspected_candidate={},inspection_args=args)
        with self.assertRaises(PermissionError):M.authorize_model_case({},batch=None,inspected={},inspection_args=args)
        with self.assertRaises(PermissionError):M.authorize_wait_comparison({},batch=None,inspected={},inspection_args=args)

    def test_model_completion_evidence_never_grants_resource_facts(self):
        M=importlib.import_module('_rv_plan_unit.rv_model_contracts')
        B=importlib.import_module('_rv_plan_unit.rv_model_binding')
        R=importlib.import_module('_rv_plan_unit.rv_resources')
        p,_,_,_=prepare([task('a',[access('a',2)])])
        p['scope']={'target':'tpu -mcpu=bm1690e -tpu-programming-model=rv','programming_model':'rv',
                    'sdk_id':'reviewed-model-builds-sha256:'+C.digest(B.REVIEWED_BUILDS),'code_id':'fixture','runtime_mode':'cmodel'}
        c=M._contract(p['scope'],C.digest(p),B.REVIEWED_BUILDS)
        ctx={'domain':'real','scope':p['scope'],'model_execution_conditions':dict(M.CONDITIONS),'resources':R.resource_context(p)}
        ctx['resources']['outstanding_commands']=C.fact(99,'EVIDENCE_SUPPORTED',['caller label'])
        ev=E.collect_evidence(p,c,ctx).as_dict()
        row=next(r for r in ev['records'] if r['field']=='resources.outstanding_commands')
        self.assertNotEqual(row['kind'],'REVIEWED_MODEL_GUARANTEE')
        row['kind']='REVIEWED_MODEL_GUARANTEE';row['source']['sha256']=C.digest(c)
        r=E.admit_evidence(p,c,ctx,ev)
        self.assertIn('model_evidence_scope_or_claim_mismatch',r['violations'])
        self.assertNotIn('resources.outstanding_commands',r['grants'])

    def test_independent_completion_interleavings(self):
        # Independent atomic completion oracle consumes the FULL proposed
        # event plan and explores host/completion interleavings, not issue order.
        from rv_completion_oracle import enumerate_completions
        a=fixture([task('a',[access('a',2)]),task('b',[access('b',2,128)])])
        cut(a,1)
        r=enumerate_completions(a[0],a[2],capture=False,coverage='explicit_prior_tasks',credit=2,max_states=1000)
        self.assertEqual(r['status'],'SAFE_IN_ENUMERATED_MODEL')
        self.assertEqual(r['completion_orders'],[['a','b'],['b','a']])
        a=fixture([task('w',[access('x',2)]),task('r',[access('x',1)])])
        cut(a,1)
        self.assertEqual(check(a)['status'],'INVALID')
        r=enumerate_completions(a[0],a[2],capture=False,coverage='explicit_prior_tasks',credit=2,max_states=1000)
        self.assertEqual(r['status'],'COUNTEREXAMPLE')
        self.assertIn('wrong_read_at_completion',r['counterexample']['rule'])
        self.assertEqual(enumerate_completions(a[0],a[1],capture=False,coverage='explicit_prior_tasks',credit=2,max_states=1)['status'],'BOUNDED')


if __name__=='__main__':unittest.main()
