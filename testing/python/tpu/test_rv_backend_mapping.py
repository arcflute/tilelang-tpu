# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""M5 risk-first compiler-only mapping tests; no SDK/runtime imports."""
from copy import deepcopy
import importlib
import unittest
from test_rv_async_proposals import setup, generated
from test_rv_plan_verify import C, V, pkg, task, access, prepare, A
from rv_completion_oracle import enumerate_completions

E = importlib.import_module(pkg.__name__ + '.rv_evidence')
B = importlib.import_module(pkg.__name__ + '.rv_backend_mapping')
K = importlib.import_module(pkg.__name__ + '.rv_mapping_verify')


def fixture(coverage='explicit_prior_tasks'):
    p, _, c, ctx = setup(coverage=coverage)
    q = generated((p, None, c, ctx))['plan']
    validation = V.verify_plan(p, q, c, ctx)
    evidence = E.collect_evidence(p, c, ctx)
    rules = B.mapping_rules('synthetic', coverage)
    return [p, q, c, ctx, validation, evidence, rules]


class MappingTests(unittest.TestCase):
    def checked(self, args, mutation=None):
        mapping = B.describe_mapping(*args)
        if mutation:
            mapping = mapping.as_dict(); mutation(mapping)
        return K.check_mapping(*args, mapping).as_dict()

    def test_generated_positive_and_independent_completion_oracle(self):
        for coverage in ('explicit_prior_tasks', 'all_prior_tasks'):
            args = fixture(coverage); result = self.checked(args)
            self.assertEqual(result['status'], 'VALID_UNDER_CONTRACT', result)
            self.assertFalse(result['execution_allowed'])
            oracle = enumerate_completions(args[0], result['checked_event_plan'], capture=False, coverage=coverage, credit=2)
            self.assertEqual(oracle['status'], 'SAFE_IN_ENUMERATED_MODEL', oracle)
            self.assertEqual(len(oracle['completion_orders']), 4)

    def test_missing_duplicate_issue_and_operand_version(self):
        mutations = [lambda m: m['events'].pop(0),
                     lambda m: m['events'].insert(0, deepcopy(m['events'][0])),
                     lambda m: m['events'][0]['operands'][0].update(allocation='x/v1'),
                     lambda m: m['events'][0]['operands'][0]['native'].update(address=128)]
        for mutate in mutations:
            self.assertEqual(self.checked(fixture(), mutate)['status'], 'INVALID')

    def test_future_or_incomplete_wait_and_wrong_rights(self):
        for mutate in (lambda w: w.update(covers=['r0']), lambda w: w.update(covers=['w0']),
                       lambda w: w.update(coverage='all_prior_tasks'),
                       lambda w: w['rights'].update(host_visible=False)):
            def change(m): mutate(next(e for e in m['events'] if e['kind']=='wait'))
            self.assertEqual(self.checked(fixture(), change)['status'], 'INVALID')

    def test_mapping_cannot_supply_resource_context(self):
        for key, value in (('capacity_per_lane', 999999), ('outstanding_commands', 999), ('reserved_per_lane', [[0,64]])):
            def change(m): m['resources'][key]['value'] = value
            self.assertEqual(self.checked(fixture(), change)['status'], 'INVALID')
        args=fixture();args[3]['resources']['reserved_per_lane']['value']=[[128,192]]
        args[4]=V.verify_plan(*args[:4]);args[5]=E.collect_evidence(args[0],args[2],args[3])
        self.assertEqual(self.checked(args)['status'],'VALID_UNDER_CONTRACT')
        def erase(m):m['resources']['reserved_per_lane']['value']=[]
        self.assertEqual(self.checked(args,erase)['status'],'INVALID')

    def test_forged_real_evidence_cannot_grant_guarantees(self):
        p, q, c, ctx, _, _, _ = fixture()
        p['scope'].update(target='tpu -mcpu=bm1690e',runtime_mode='pcie',sdk_id='unknown-sdk')
        ctx['scope']=deepcopy(p['scope']);ctx['domain']='real'
        c=C.unknown_contract(p['scope'], ['copy']);c['facts']['effects_complete']=C.fact(True,'EVIDENCE_SUPPORTED',['proven=True'])
        record={'id':'self-label','claim':'everything completes','operations':['copy'],'scope':deepcopy(p['scope']),
                'field':'waits.all.source_reusable','value':True,'kind':'REVIEWED_GUARANTEE',
                'source':{'uri':'self','sha256':'0'*64,'locator':'line 1','summary':'assertion'},
                'supported_scope':'all','unsupported_scope':[],'proven':True}
        bundle=E.collect_evidence(p,c,ctx,records=[record])
        admitted=E.admit_evidence(p,c,ctx,bundle)
        self.assertIsNone(admitted['grants'].get('waits.all.source_reusable'))
        self.assertIsNone(C.known(c['facts']['effects_complete'],c))

    def test_stale_inputs_and_mutable_mapping(self):
        args=fixture();mapping=B.describe_mapping(*args);result=K.check_mapping(*args,mapping)
        self.assertTrue(result.is_current(*args,mapping))
        data=mapping.as_dict();data['events'][0]['task']='wrong'
        self.assertFalse(result.is_current(*args,data))
        self.assertEqual(mapping.as_dict()['events'][0]['task'],'w0')
        args[3]['resources']['outstanding_commands']['value']=3
        self.assertFalse(result.is_current(*args,mapping))
        self.assertEqual(K.check_mapping(*args,mapping).as_dict()['status'],'INVALID')

    def test_checker_does_not_call_mapping_generator(self):
        args=fixture();mapping=B.describe_mapping(*args);saved=B.describe_mapping
        def fail(*a,**kw): raise AssertionError('generator called by checker')
        B.describe_mapping=fail
        try:self.assertEqual(K.check_mapping(*args,mapping).as_dict()['status'],'VALID_UNDER_CONTRACT')
        finally:B.describe_mapping=saved

    def test_bool_cannot_impersonate_native_integer_or_evidence_fact(self):
        def change(m): m['events'][0]['operands'][0]['native']['address']=False
        self.assertEqual(self.checked(fixture(),change)['status'],'INVALID')
        args=fixture();bundle=args[5].as_dict()
        record=next(r for r in bundle['records'] if r['field']=='waits.all.source_reusable')
        record['value']=1
        args[5]=bundle
        self.assertTrue(E.admit_evidence(args[0],args[2],args[3],bundle)['violations'])

    def test_configuration_definition_use_and_order(self):
        p,_,c,ctx=setup([task('w',[access('x',2)],state='TR8'),task('r',[access('x',1)],state='TR8')])
        q=generated((p,None,c,ctx))['plan'];args=[p,q,c,ctx,V.verify_plan(p,q,c,ctx),E.collect_evidence(p,c,ctx),B.mapping_rules('synthetic','explicit_prior_tasks')]
        self.assertEqual(self.checked(args)['status'],'VALID_UNDER_CONTRACT')
        for which in ('definition','usage','order','target'):
            def change(m):
                cfg=next(e for e in m['events'] if e['kind']=='configure')
                issue=next(e for e in m['events'] if e['kind']=='issue')
                if which=='definition': cfg['definitions'][0]['storage']='TR9'
                elif which=='usage': issue['states'][0]['storage']='TR9'
                elif which=='target':cfg['target']='imaginary_sdk_api'
                else:m['events'][0],m['events'][1]=m['events'][1],m['events'][0]
            self.assertEqual(self.checked(args,change)['status'],'INVALID',which)

    def test_wait_categories_final_drain_and_task_identity(self):
        for which in ('category','missing_final','task','version','layout','padding','future'):
            def change(m):
                wait=next(e for e in m['events'] if e['kind']=='wait')
                first=next(e for e in m['events'] if e['kind']=='issue')
                if which=='category': wait['instruction_classes']=[]
                elif which=='missing_final':m['events'].pop()
                elif which=='task':first['task']='r1'
                elif which=='version':first['operands'][0]['version']=1
                elif which=='layout':first['operands'][0]['native']['layout']='flattened'
                elif which=='padding':first['operands'][0]['native']['padding']='none'
                else: wait['covers']+=['r0']
            self.assertEqual(self.checked(fixture(),change)['status'],'INVALID',which)

    def test_separate_completion_rights_no_done_shortcut(self):
        for field in ('source_reusable','target_reusable','configuration_reusable','target_visible_to'):
            args=fixture();args[2]['waits']['all']['facts'][field]=C.fact()
            args[4]=V.verify_plan(*args[:4]);args[5]=E.collect_evidence(args[0],args[2],args[3])
            mapping=B.describe_mapping(*args);data=mapping.as_dict()
            result=K.check_mapping(*args,mapping).as_dict()
            # Even a field not needed by this specific data-only example is not
            # silently promoted. The full mapped wait still declares it unknown.
            key='host_visible' if field=='target_visible_to' else field
            self.assertIsNone(next(e for e in data['events'] if e['kind']=='wait')['rights'][key])
            next(e for e in data['events'] if e['kind']=='wait')['rights'][key]=True
            self.assertEqual(K.check_mapping(*args,data).as_dict()['status'],'INVALID')

    def test_global_backend_requires_reproposal_and_revalidation(self):
        args=fixture();mapping=B.describe_mapping(*args)
        args[6]=B.mapping_rules('synthetic','all_prior_tasks')
        self.assertEqual(K.check_mapping(*args,mapping).as_dict()['status'],'INVALID')
        # Even a regenerated table may not reinterpret a selective plan/contract.
        self.assertEqual(self.checked(args)['status'],'INVALID')
        reproposed=B.repropose_global(args[0],args[2],args[3])
        self.assertFalse(reproposed['prior_validation_reused'])
        self.assertNotEqual(reproposed['planning_contract_digest'],C.digest(args[2]))
        args[2]=reproposed['planning_contract']
        args[1]=reproposed['preview']['candidates'][1]['plan']
        args[4]=V.verify_plan(*args[:4]);args[5]=E.collect_evidence(args[0],args[2],args[3])
        self.assertEqual(self.checked(args)['status'],'VALID_UNDER_CONTRACT')
        reverse=fixture('all_prior_tasks');reverse[6]=B.mapping_rules('synthetic','explicit_prior_tasks')
        self.assertEqual(self.checked(reverse)['status'],'INVALID')

    def test_all_input_identities_and_rule_changes_expire_validation(self):
        for index in range(7):
            args=fixture();mapping=B.describe_mapping(*args);checked=K.check_mapping(*args,mapping)
            if index==0:args[0]['tasks'][0]['origin']='different-source'
            elif index==1:args[1]['events'].reverse()
            elif index==2:args[2]['scope']['sdk_id']='different-sdk'
            elif index==3:args[3]['scope']['runtime_mode']='pcie'
            elif index==4:
                args[4]=V.verify_plan(args[0],args[1],args[2],dict(args[3],domain='real'))
            elif index==5:
                args[5]=args[5].as_dict();args[5]['records'][0]['source']['sha256']='f'*64
            else:args[6]['version']='candidate-new-rules'
            self.assertFalse(checked.is_current(*args,mapping),index)
            self.assertEqual(K.check_mapping(*args,mapping).as_dict()['status'],'INVALID',index)
        args=fixture();mapping=B.describe_mapping(*args);checked=K.check_mapping(*args,mapping)
        self.assertFalse(checked.is_current(*args,mapping,code={'source':'changed','events':[]}))
        code={'source':'synthetic-description-only','producer':{'CPU_sha256':'a'*64}}
        mapping=B.describe_mapping(*args,code=code);checked=K.check_mapping(*args,mapping,code=code)
        code['producer']['CPU_sha256']='b'*64
        self.assertFalse(checked.is_current(*args,mapping,code=code))
        self.assertEqual(K.check_mapping(*args,mapping,code=code).as_dict()['status'],'INVALID')

    def test_synthetic_scope_and_evidence_cannot_leak_to_real(self):
        args=fixture();bundle=args[5]
        args[0]['scope']['target']='tpu -mcpu=bm1690e';args[0]['scope']['runtime_mode']='pcie'
        args[2]['scope']=deepcopy(args[0]['scope']);args[3]['scope']=deepcopy(args[0]['scope'])
        args[3]['domain']='real';args[4]=V.verify_plan(*args[:4])
        self.assertTrue(E.admit_evidence(args[0],args[2],args[3],bundle)['violations'])
        self.assertEqual(self.checked(args)['status'],'INVALID')

    def test_policy_budget_only_restricts_and_requires_new_validation(self):
        args=fixture();mapping=B.describe_mapping(*args)
        old=deepcopy(args[3]);new=E.restrict_budget(old,64)
        self.assertEqual(old,args[3]);self.assertEqual(new['resources']['capacity_per_lane'],old['resources']['capacity_per_lane'])
        args[3]=new
        self.assertEqual(K.check_mapping(*args,mapping).as_dict()['status'],'INVALID')
        for value in (129,True,0,-1):
            with self.assertRaises(ValueError):E.restrict_budget(old,value)

    def test_producer_summary_and_cached_status_are_not_authority(self):
        args=fixture();mapping=B.describe_mapping(*args).as_dict()
        mapping.update(passed=True,task_count=0,final_state='done',evidence_admission={'grants':{'all':True}})
        mapping['events'].pop()
        self.assertEqual(K.check_mapping(*args,mapping).as_dict()['status'],'INVALID')
        bad=fixture();bad[1]['events'].pop()
        actual=V.verify_plan(*bad[:4])
        forged=actual.as_dict();forged['status']='VALID_UNDER_CONTRACT'
        bad[4]=V.ValidationResult(__import__('json').dumps(forged),actual.fingerprints)
        self.assertEqual(self.checked(bad)['status'],'INVALID')

    def test_oracle_budget_is_unverified_not_passed(self):
        args=fixture();result=self.checked(args)
        oracle=enumerate_completions(args[0],result['checked_event_plan'],capture=False,
                                    coverage='explicit_prior_tasks',credit=2,max_states=1)
        self.assertEqual(oracle['status'],'BOUNDED')

    def test_device_visibility_cannot_replace_final_host_visibility(self):
        p,q,c,ctx=prepare([task('load',[A('input',1,'GMEM',((0,4),)),access('x',2)]),
                           task('store',[access('x',1),A('output',2,'GMEM',((0,4),))])])
        c['waits']['all']['facts']['target_visible_to']['value']=['device']
        args=[p,q,c,ctx,V.verify_plan(p,q,c,ctx),E.collect_evidence(p,c,ctx),B.mapping_rules('synthetic','explicit_prior_tasks')]
        result=self.checked(args)
        self.assertEqual(result['status'],'INVALID')
        self.assertTrue(any('final_output_not_visible' in r['rule'] for r in result['violations']))

    def test_source_identity_observations_never_admit_rights(self):
        args=fixture();p,_,_,ctx=args[:4]
        p['scope'].update(target='tpu -mcpu=bm1690e',runtime_mode='pcie')
        ctx['domain']='real';ctx['scope']=deepcopy(p['scope'])
        c=C.unknown_contract(p['scope'],['copy'])
        for name in ('CODE_OBSERVATION','WRAPPER_OBSERVATION','LIMITED_EXPERIMENT','REVIEWED_GUARANTEE'):
            r={'id':name,'kind':name,'field':'waits.all.source_reusable','value':True,'claim':'source release',
               'operations':['copy'],'scope':deepcopy(p['scope']),
               'source':{'uri':'contract','sha256':C.digest(c),'locator':'a real matching hash','summary':'observation only'},
               'supported_scope':'one observed file/configuration','unsupported_scope':['general source reuse']}
            admitted=E.admit_evidence(p,c,ctx,E.collect_evidence(p,c,ctx,records=[r]))
            self.assertIsNone(admitted['grants'].get('waits.all.source_reusable'),name)

    def test_each_scope_dimension_and_evidence_provider_are_bound(self):
        for key in ('sdk_id','target','code_id','runtime_mode','programming_model'):
            args=fixture();record=args[5].as_dict();record['records'][0]['scope'][key]='another'
            self.assertIn('evidence_scope_or_operation_mismatch',E.admit_evidence(args[0],args[2],args[3],record)['violations'])
        args=fixture();record=args[5].as_dict();record['provider_version']='self-provider'
        self.assertIn('evidence_identity_changed',E.admit_evidence(args[0],args[2],args[3],record)['violations'])


if __name__ == '__main__': unittest.main()
