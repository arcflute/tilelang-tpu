# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Standard-library checks of the conditional rule; never SDK observations."""
from copy import deepcopy
import importlib
import unittest
from test_rv_plan_verify import pkg, C
import test_rv_shadow_schedule as event_tests

W=importlib.import_module(pkg.__name__+'.rv_wait_binding')
V=importlib.import_module(pkg.__name__+'.rv_wait_binding_check')
B=importlib.import_module(pkg.__name__+'.rv_model_binding')


class ConditionalWaitTests(unittest.TestCase):
    def rule(self):
        scope={'target':'tpu -mcpu=bm1690e -tpu-programming-model=rv','programming_model':'rv',
               'runtime_mode':'cmodel','sdk_id':'reviewed-model-builds-sha256:'+C.digest(B.REVIEWED_BUILDS),
               'code_id':'source'}
        return W.reviewed_rule(scope,B.REVIEWED_BUILDS)

    def test_fixed_theorem_is_not_an_instantiated_right(self):
        r=self.rule()
        self.assertEqual(r['instantiated_rights'],[])
        self.assertTrue(all(c['established']=='UNKNOWN' for c in r['conditions']))
        self.assertIn('host_visible',r['ungranted'])
        self.assertIn('configuration_capture_at_issue',r['ungranted'])
        self.assertIn('command_credits',r['ungranted'])
        self.assertFalse(r['execution_allowed'])
        r['conditions'][0]['established']=True
        self.assertEqual(self.rule()['conditions'][0]['established'],'UNKNOWN')

    def test_no_board_or_other_build_substitution(self):
        r=self.rule()
        for scope,build in [(dict(r['scope'],runtime_mode='hardware'),r['builds']),
                            (r['scope'],dict(r['builds'],engine='0'*64))]:
            with self.assertRaises(ValueError):W.reviewed_rule(scope,build)

    def test_repeat_wait_retains_previous_completion_term(self):
        fixture=event_tests.EventConsumerChecks();fixture.setUp()
        z=V.prefixes(fixture.p,fixture.q)
        self.assertEqual(z['status'],'VALID_UNDER_CONTRACT')
        self.assertEqual(z['waits'][0]['previously_completed_if_conditions_hold'],[])
        previous=[]
        for w in z['waits']:
            self.assertEqual(w['previously_completed_if_conditions_hold'],previous)
            self.assertEqual(previous+w['newly_covered_if_conditions_hold'],w['covers'])
            self.assertFalse(w['runtime_values_observed'])
            previous=w['covers']
        self.assertEqual(z['condition_instance_status'],'UNKNOWN')

    def test_known_prefix_error_precedes_unknown_entry(self):
        fixture=event_tests.EventConsumerChecks();fixture.setUp()
        q=deepcopy(fixture.q);next(e for e in q['events'] if e['kind']=='wait')['covers'].append('future')
        z=V.prefixes(fixture.p,q)
        self.assertEqual(z['status'],'INVALID')
        self.assertEqual(z['condition_instance_status'],'UNKNOWN')

    def test_new_artifact_rejected_before_old_permit_dispatch(self):
        class Candidate:
            def as_dict(self):return {'kind':W.KIND,'execution_allowed':True}
        with self.assertRaises(PermissionError):
            B.admit_private_build(Candidate(),{},inputs_digest='x',toolchain_sha256='0'*64,
                                  purpose='model_library',inspection_args=())

if __name__=='__main__':unittest.main()
