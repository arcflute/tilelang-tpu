# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Goal, handoff and partial-right regressions; no SDK/TVM imports."""
from test_rv_plan_verify import (A, C, L, V, access, task, prepare, run, rules)
from copy import deepcopy
import importlib
import unittest
B = importlib.import_module('_rv_plan_unit.rv_validation_boundary')
AP = importlib.import_module('_rv_plan_unit.rv_async_proposals')


def copy_args():
    args = prepare([task('load', [A('in',1,'GMEM',((0,4),)), access('x',2)], state='desc'),
                    task('store', [access('x',1), A('out',2,'GMEM',((0,4),))], state='desc')])
    args[2]['waits']['all']['facts']['target_visible_to'] = C.fact(['device'],'SYNTHETIC',['device only fixture'])
    return args


def kernel(args, **kw):
    args = list(deepcopy(args))
    args[3] = B.kernel_context(args[3], code_identity={'candidate_C':'synthetic-fixture'}, **kw)
    return args


class BoundaryTests(unittest.TestCase):
    def test_default_still_requires_host_and_kernel_exports_obligation(self):
        args=copy_args()
        self.assertEqual(run(args)['status'],'INVALID')
        self.assertIn('final_output_not_visible',rules(run(args)))
        k=kernel(args);v=V.verify_plan(*k);r=v.as_dict()
        self.assertEqual(r['status'],'VALID_UNDER_CONTRACT',r)
        self.assertEqual(r['host_handoff']['outputs'][0]['host_required'],['host_visibility'])
        self.assertEqual(r['host_handoff']['outputs'][0]['final_producer'],'store')
        self.assertFalse(r['host_handoff']['full_chain_ready'])
        self.assertEqual(B.check_handoff(*k,v,r['host_handoff'])['status'],'BOUND_HANDOFF')
        self.assertFalse(r['hardware_execution_evidence'])

    def test_candidate_cannot_change_goal_with_final_consumers(self):
        k=kernel(copy_args());v=V.verify_plan(*k)
        k[1]['final_consumers']=['device']
        self.assertFalse(v.is_current(*k));self.assertEqual(run(k)['status'],'INVALID')

    def test_goal_code_sdk_mode_and_handoff_staleness(self):
        k=kernel(copy_args());v=V.verify_plan(*k);h=v.as_dict()['host_handoff']
        bad=deepcopy(h);bad['outputs'][0]['host_required']=[]
        self.assertEqual(B.check_handoff(*k,v,bad)['status'],'INVALID')
        for field in ('sdk_id','runtime_mode'):
            changed=deepcopy(k);changed[2]['scope'][field]='changed'
            self.assertFalse(v.is_current(*changed))
            self.assertEqual(run(changed)['status'],'INVALID')
        for mutation in ('scope','code_identity'):
            changed=deepcopy(k);changed[3]['verification_goal'][mutation]='full_chain' if mutation=='scope' else {'candidate_C':'changed'}
            self.assertFalse(v.is_current(*changed))
            self.assertEqual(B.check_handoff(*changed,v,h)['status'],'INVALID')
        detached=v.as_dict();detached['host_handoff']['outputs'].clear()
        self.assertTrue(v.as_dict()['host_handoff']['outputs'])

    def test_pending_kernel_uses_cannot_be_exported_as_host_only(self):
        for fact,required in [('source_reusable','kernel_exit_pending_source'),
                              ('target_reusable','kernel_exit_pending_write'),
                              ('configuration_reusable','kernel_exit_pending_configuration'),
                              ('execution_complete','completion_not_established')]:
            for value,status in [(False,'SYNTHETIC'),(None,'UNKNOWN')]:
                with self.subTest(fact=fact,value=value):
                    k=kernel(copy_args());k[2]['waits']['all']['facts'][fact]=C.fact(value,status,['fixture'] if status=='SYNTHETIC' else [])
                    r=run(k);self.assertIn(required,rules(r));self.assertNotEqual(r['status'],'VALID_UNDER_CONTRACT')

    def test_device_visibility_not_assumed_from_execution_complete(self):
        k=kernel(copy_args());k[2]['waits']['all']['facts']['target_visible_to']=C.fact()
        self.assertIn('read_before_target_visible',rules(run(k)))
        self.assertEqual(run(k)['status'],'UNKNOWN')

    def test_only_needed_rights_not_all_rights_for_all_waits(self):
        k=kernel(copy_args())
        # Last wait needs no device-visible new result: no later device reader.
        k[2]['waits']['exit']=deepcopy(k[2]['waits']['all'])
        k[2]['waits']['exit']['facts']['target_visible_to']=C.fact()
        for e in k[1]['events']:
            if e['kind']=='wait' and 'store' in e['covers']: e['rule']='exit'
        r=run(k);self.assertEqual(r['status'],'VALID_UNDER_CONTRACT',r)
        self.assertEqual(r['host_handoff']['host_status'],'UNPROVEN')

    def test_configuration_capture_and_completion_are_separate(self):
        k=kernel(copy_args());k[2]['facts']['configuration_capture_at_issue']=C.fact(True,'SYNTHETIC',['fixture'])
        k[2]['waits']['all']['facts']['configuration_reusable']=C.fact()
        self.assertEqual(run(k)['status'],'VALID_UNDER_CONTRACT')
        k[2]['facts']['configuration_capture_at_issue']=C.fact()
        self.assertIn('kernel_exit_pending_configuration',rules(run(k)))

    def test_no_final_drain_and_unknown_effects_remain(self):
        k=kernel(copy_args());k[1]['events']=[e for e in k[1]['events'] if e['kind']!='wait' or e['covers']==['load']]
        self.assertEqual(run(k)['status'],'INVALID')
        k=kernel(copy_args());k[0]['tasks'][0]['unknown']=['unknown_scratch']
        k[1]=L.original_plan(k[0],wait_each=True);k[3]['resources']['program_digest']=C.digest(k[0])
        self.assertIn('unknown_semantic_effect',rules(run(k)))

    def test_serial_demand_does_not_invent_queue_capacity(self):
        k=kernel(copy_args(),serial_original_storage=True)
        k[3]['resources']['outstanding_commands']=C.fact()
        r=run(k);self.assertEqual(r['status'],'VALID_UNDER_CONTRACT',r)
        self.assertEqual(r['derived_serial_demand']['max_outstanding'],1)
        self.assertFalse(r['derived_serial_demand']['hardware_capacity_claim'])
        k[1]['events']=[e for e in k[1]['events'] if e['kind']!='wait']+[k[1]['events'][-1]]
        self.assertIsNone(run(k)['derived_serial_demand'])
        self.assertNotEqual(run(k)['status'],'VALID_UNDER_CONTRACT')

    def test_known_missing_reuse_not_masked_by_unknown_completion(self):
        k=kernel(copy_args())
        k[2]['waits']['all']['facts']['execution_complete']=C.fact()
        k[2]['waits']['all']['facts']['target_reusable']=C.fact(False,'SYNTHETIC',['fixture'])
        r=run(k)
        self.assertEqual(r['status'],'INVALID')
        self.assertTrue(any(x['rule']=='kernel_exit_pending_write' for x in r['violations']))
        self.assertEqual(r['host_handoff']['host_status'],'NO_VALID_KERNEL_HANDOFF')
        self.assertTrue(r['host_handoff']['kernel_violations_retained'])

    def test_serial_goal_requires_completion_before_next_issue(self):
        k=kernel(copy_args(),serial_original_storage=True)
        k[2]['waits']['ready']=deepcopy(k[2]['waits']['all'])
        k[2]['waits']['ready']['facts']['execution_complete']=C.fact(False,'SYNTHETIC',['not a completion wait'])
        k[1]['events'][2]['rule']='ready'
        self.assertEqual(run(k)['status'],'INVALID')
        self.assertIn('serial_scope_predecessor_not_complete',rules(run(k)))
        k[3]['verification_goal']['serial_original_storage']=False
        self.assertEqual(run(k)['status'],'VALID_UNDER_CONTRACT')

    def test_async_goal_selection_retains_default(self):
        args=copy_args()
        full=AP.propose_async_plans(*[args[i] for i in (0,2,3)])
        k=kernel(args)
        partial=AP.propose_async_plans(*[k[i] for i in (0,2,3)])
        # A global producer cannot acquire host rights just from device rights.
        self.assertNotEqual(C.digest(full),C.digest(partial))
        self.assertTrue(any(c['verification']['status']=='VALID_UNDER_CONTRACT' for c in partial['candidates']))
        self.assertFalse(any(c['verification']['status']=='VALID_UNDER_CONTRACT' for c in full['candidates']))


if __name__ == '__main__': unittest.main()
