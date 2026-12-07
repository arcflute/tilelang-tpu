# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Finite async generation, independent verification and completion-order tests."""
from copy import deepcopy
import importlib
import unittest
from test_rv_plan_proposals import chain
from test_rv_plan_verify import A, C, V, R, pkg, access, task, prepare, run, rules, replace, native
from rv_completion_oracle import enumerate_completions

M = importlib.import_module(pkg.__name__ + '.rv_async_proposals')


def setup(tasks=None, *, credit=2, budget=128, coverage='explicit_prior_tasks', capture=False):
    p, q, c, ctx = prepare(chain(2) if tasks is None else tasks)
    ctx['resources']['outstanding_commands']['value'] = credit
    ctx['resources']['budget_per_lane']['value'] = budget
    c['waits']['all']['coverage'] = coverage
    c['facts']['configuration_capture_at_issue'] = C.fact(capture, 'SYNTHETIC', ['test capture assumption'])
    return p, q, c, ctx


def generated(args, strategy='async_ready_first'):
    p, _, c, ctx = args
    out = M.propose_async_plans(p, c, ctx)
    matches = [x for x in out['candidates'] if x['strategy'] == strategy]
    if not matches: raise AssertionError(out['stopped'])
    return matches[0]


class AsyncTests(unittest.TestCase):
    def assert_bad(self, args, rule):
        v = run(args)
        self.assertEqual(v['status'], 'INVALID', v)
        self.assertIn(rule, rules(v))

    def test_auto_two_in_flight_two_waits_both_granularities(self):
        for coverage in ('explicit_prior_tasks', 'all_prior_tasks'):
            args = setup(coverage=coverage)
            p, _, c, ctx = args
            out = M.propose_async_plans(p, c, ctx)
            self.assertEqual(out['status'], 'COMPLETE')
            self.assertEqual(out['candidates'][0]['verification']['structural_metrics']['wait_events'], 4)
            for x in out['candidates'][1:]:
                v = x['verification']; events = x['plan']['events']
                self.assertEqual(v['status'], 'VALID_UNDER_CONTRACT', v)
                self.assertEqual([e['task'] for e in events if e['kind'] == 'issue'], ['w0', 'w1', 'r0', 'r1'])
                self.assertEqual(v['structural_metrics']['peak_in_flight_tasks'], 2)
                self.assertEqual(v['structural_metrics']['wait_events'], 2)
                self.assertEqual(v['structural_metrics']['peak_live_bytes_per_lane'], 128)
                waits = [e for e in events if e['kind'] == 'wait']
                self.assertEqual(waits[0]['covers'], ['w0', 'w1'])
                self.assertEqual(waits[-1]['covers'], ['w0', 'w1', 'r0', 'r1'] if coverage == 'all_prior_tasks' else ['r0', 'r1'])
                self.assertTrue(all(e['reasons'] for e in waits))
                self.assertFalse(v['hardware_execution_evidence'])

    def test_credit_one_and_one_version_budget_serialize(self):
        for credit, budget in ((1, 128), (2, 64)):
            args = setup(credit=credit, budget=budget)
            for strategy in ('async_ready_first', 'async_memory_pressure'):
                x = generated(args, strategy)
                self.assertEqual(x['verification']['status'], 'VALID_UNDER_CONTRACT', x)
                self.assertEqual(x['verification']['structural_metrics']['peak_in_flight_tasks'], 1)
                if budget == 64:
                    self.assertEqual({a['version'] for a in x['plan']['allocations'].values()}, {0})

    def test_wait_after_consumer_wrong_or_unissued_coverage(self):
        for mutation, rule in (('late', 'read_before_target_visible'), ('wrong', 'read_before_target_visible'),
                               ('future', 'wait_does_not_cover_prior_issue')):
            args = list(setup()); args[1] = deepcopy(generated(args)['plan']); es = args[1]['events']
            i = next(i for i, e in enumerate(es) if e['kind'] == 'wait')
            if mutation == 'late': es[i], es[i+1] = es[i+1], es[i]
            if mutation == 'wrong': es[i]['covers'] = ['w1']
            if mutation == 'future': es[i]['covers'].append('r0')
            self.assert_bad(args, rule)

    def test_global_wait_cannot_select_subset_or_merge_across_issue(self):
        args = list(setup(coverage='all_prior_tasks')); args[1] = deepcopy(generated(args)['plan'])
        waits = [e for e in args[1]['events'] if e['kind'] == 'wait']
        waits[0]['covers'] = ['w0']
        self.assert_bad(args, 'global_wait_coverage_mismatch')
        args = list(setup()); args[1] = deepcopy(generated(args)['plan'])
        waits = [e for e in args[1]['events'] if e['kind'] == 'wait']
        waits[0]['covers'] += waits[1]['covers']
        args[1]['events'].remove(waits[1])
        self.assert_bad(args, 'wait_does_not_cover_prior_issue')

    def test_overlapping_versions_and_wrong_binding_rejected(self):
        for mutation in ('address', 'binding'):
            args = list(setup()); args[1] = deepcopy(generated(args)['plan'])
            if mutation == 'address': args[1]['allocations']['x/v1']['native']['address'] = 0
            else: args[1]['bindings']['r0'] = ['x/v1']
            self.assert_bad(args, 'wrong_value_or_version')

    def test_credits_are_independent_not_candidate_claim(self):
        args = list(setup()); args[1] = deepcopy(generated(args)['plan'])
        args[3]['resources']['outstanding_commands']['value'] = 1
        args[1]['outstanding_commands'] = 1000
        self.assert_bad(args, 'outstanding_command_limit_exceeded')
        args[3]['resources']['outstanding_commands'] = C.fact()
        self.assertEqual(run(args)['status'], 'UNKNOWN')
        out = M.propose_async_plans(args[0], args[2], args[3])
        self.assertEqual(len(out['candidates']), 1)
        self.assertIn('outstanding_commands', str(out['stopped']))

    def test_legacy_context_missing_new_credits_is_unknown_not_invalid(self):
        args = list(setup()); args[1] = deepcopy(generated(args)['plan'])
        del args[3]['resources']['outstanding_commands']
        del args[3]['resources']['outstanding_definition']
        result = run(args)
        self.assertEqual(result['status'], 'UNKNOWN', result)
        self.assertIn('resource_unknown:outstanding_commands', rules(result))

    def test_capture_controls_and_early_configuration_rewrite(self):
        ts = [replace(t, states=(A('TR9', 3, 'configuration'),)) for t in chain(2)]
        for capture in (False, None, True):
            args = setup(ts, capture=capture)
            x = generated(args)
            self.assertEqual(x['verification']['status'], 'VALID_UNDER_CONTRACT', x)
            self.assertEqual(x['verification']['structural_metrics']['peak_in_flight_tasks'], 2 if capture else 1)
        args = list(setup(ts, capture=True)); args[1] = deepcopy(generated(args)['plan'])
        args[2]['facts']['configuration_capture_at_issue'] = C.fact(False, 'SYNTHETIC', ['opposite control'])
        self.assert_bad(args, 'configuration_overwritten_in_flight')
        args[2]['facts']['configuration_capture_at_issue'] = C.fact()
        self.assertEqual(run(args)['status'], 'UNKNOWN')

    def test_completion_not_source_release_visibility_or_config_rights(self):
        args = list(setup()); args[1] = deepcopy(generated(args)['plan'])
        args[2]['waits']['all']['facts']['target_visible_to'] = C.fact()
        self.assertEqual(run(args)['status'], 'UNKNOWN')
        out = M.propose_async_plans(args[0], args[2], args[3])
        self.assertEqual(len(out['candidates']), 1)
        self.assertIn('wait_rights', str(out['stopped']))
        args = list(setup(credit=1, budget=64)); args[1] = deepcopy(generated(args)['plan'])
        args[2]['waits']['all']['facts']['source_reusable'] = C.fact()
        self.assertEqual(run(args)['status'], 'UNKNOWN')

    def test_multiconsumer_one_wait_not_enough_and_future_value_survives(self):
        ts = [task('w', [access('x', 2)]), task('a', [access('x', 1)]),
              task('b', [access('x', 1)]), task('overwrite', [access('x', 2)])]
        args = list(setup(ts, budget=64, credit=2)); x = generated(args); args[1] = deepcopy(x['plan'])
        self.assertEqual(x['verification']['status'], 'VALID_UNDER_CONTRACT')
        waits = [e for e in args[1]['events'] if e['kind'] == 'wait']
        reuse = next(e for e in waits if 'a' in e['covers'] and 'b' in e['covers'])
        reuse['covers'] = ['a']
        self.assert_bad(args, 'source_overwrite_before_release')
        # After w's wait the still-needed value must reserve 64 bytes, not zero.
        trace = x['verification']['lifecycle_events']
        wi = next(e['event'] for e in trace if e['kind'] == 'wait')
        self.assertTrue(any(e['kind'] == 'live_reservations' and e['event'] == wi and e['bytes_per_lane'] == 64 for e in trace))

    def test_final_writeback_not_drained(self):
        ts = [task('w', [access('x', 2)]), task('store', [access('x', 1), A('g', 2, 'GMEM', ((0, 4),))])]
        args = list(setup(ts)); args[1] = deepcopy(generated(args)['plan']); args[1]['events'].pop()
        self.assert_bad(args, 'final_output_not_visible')
        self.assertIn('completion_not_established', rules(run(args)))

    def test_recurrence_and_numerical_edges_not_renamed(self):
        ts = [task('w', [access('x', 2)]), task('a', [access('x', 3)]), task('b', [access('x', 3)])]
        args = list(setup(ts)); x = generated(args)
        self.assertEqual(x['verification']['status'], 'VALID_UNDER_CONTRACT', x)
        self.assertEqual([e['task'] for e in x['plan']['events'] if e['kind'] == 'issue'], ['w', 'a', 'b'])
        self.assertEqual(x['verification']['structural_metrics']['peak_in_flight_tasks'], 1)
        args[1] = deepcopy(x['plan']); es = args[1]['events']; ai = next(i for i,e in enumerate(es) if e.get('task') == 'a'); bi = next(i for i,e in enumerate(es) if e.get('task') == 'b')
        es[ai], es[bi] = es[bi], es[ai]
        self.assert_bad(args, 'original_semantic_order_violated')

    def test_context_input_and_plan_mutation_expire_result(self):
        for which in range(4):
            args = list(setup()); args[1] = deepcopy(generated(args)['plan'])
            v = V.verify_plan(*args)
            self.assertTrue(v.is_current(*args))
            args[which]['changed_after_validation'] = True
            self.assertFalse(v.is_current(*args))

    def test_numerical_group_requires_completion_not_just_issue_order(self):
        ts = [task('a', [access('x', 2)], source={'numerical_order_group': 'ordered'}),
              task('b', [access('y', 2, 64)], source={'numerical_order_group': 'ordered'})]
        args = list(setup(ts)); x = generated(args)
        self.assertEqual(x['verification']['status'], 'VALID_UNDER_CONTRACT')
        self.assertEqual(x['verification']['structural_metrics']['peak_in_flight_tasks'], 1)
        args[1] = deepcopy(x['plan'])
        args[1]['events'] = [e for e in args[1]['events'] if not (e['kind'] == 'wait' and e['covers'] == ['a'])]
        self.assert_bad(args, 'numerical_predecessor_not_complete')

    def test_known_credit_violation_not_hidden_by_an_unknown_completion(self):
        args = list(setup([task('w', [access('x', 2)]), task('a', [access('y', 2, 64)]),
                           task('b', [access('z', 2, 128)])], credit=1, budget=192))
        args[2]['waits']['uncertain'] = deepcopy(args[2]['waits']['all'])
        args[2]['waits']['uncertain']['facts']['execution_complete'] = C.fact()
        args[1]['events'] = [{'kind': 'issue', 'task': 'w'}, {'kind': 'wait', 'rule': 'uncertain', 'covers': ['w']},
                             {'kind': 'issue', 'task': 'a'}, {'kind': 'issue', 'task': 'b'},
                             {'kind': 'wait', 'rule': 'all', 'covers': ['w', 'a', 'b']}]
        self.assert_bad(args, 'outstanding_command_limit_exceeded')

    def test_completion_oracle_all_orders_and_bad_interleavings(self):
        for coverage in ('explicit_prior_tasks', 'all_prior_tasks'):
            args = setup(coverage=coverage); x = generated(args)
            r = enumerate_completions(args[0], x['plan'], capture=False, coverage=coverage, credit=2)
            self.assertEqual(r['status'], 'SAFE_IN_ENUMERATED_MODEL', r)
            self.assertEqual(len(r['completion_orders']), 4, r)
            self.assertIn(['w1', 'w0', 'r1', 'r0'], r['completion_orders'])
        bad = deepcopy(x['plan']); bad['events'] = [e for e in bad['events'] if not (e['kind'] == 'wait' and 'r0' not in e['covers'])]
        r = enumerate_completions(args[0], bad, capture=False, coverage=coverage, credit=4)
        self.assertEqual(r['status'], 'COUNTEREXAMPLE', r)
        self.assertIn('wrong_read', r['counterexample']['rule'])
        r = enumerate_completions(args[0], x['plan'], capture=False, coverage=coverage, credit=2, max_states=1)
        self.assertEqual(r['status'], 'BOUNDED')

    def test_oracle_multiconsumer_config_and_same_address(self):
        multi = [task('w', [access('x', 2)]), task('a', [access('x', 1)]),
                 task('b', [access('x', 1)]), task('overwrite', [access('x', 2)])]
        args = setup(multi, budget=64); x = generated(args)
        r = enumerate_completions(args[0], x['plan'], capture=False, coverage='explicit_prior_tasks', credit=2)
        self.assertEqual(r['status'], 'SAFE_IN_ENUMERATED_MODEL', r)
        self.assertEqual(len(r['completion_orders']), 2)
        q = deepcopy(x['plan'])
        next(e for e in q['events'] if e['kind'] == 'wait' and set(e['covers']) == {'a', 'b'})['covers'] = ['a']
        self.assertEqual(enumerate_completions(args[0], q, capture=False, coverage='explicit_prior_tasks', credit=2)['status'], 'COUNTEREXAMPLE')
        ts = [replace(t, states=(A('TR9', 3, 'configuration'),)) for t in chain(2)]
        args = setup(ts, capture=True); x = generated(args)
        r = enumerate_completions(args[0], x['plan'], capture=True, coverage='explicit_prior_tasks', credit=2)
        self.assertEqual(r['status'], 'SAFE_IN_ENUMERATED_MODEL', r)
        self.assertGreaterEqual(len(r['completion_orders']), 4)
        r = enumerate_completions(args[0], x['plan'], capture=False, coverage='explicit_prior_tasks', credit=2)
        self.assertEqual(r['status'], 'COUNTEREXAMPLE', r)
        args = setup(); q = deepcopy(generated(args)['plan']); q['allocations']['x/v1']['native']['address'] = 0
        self.assertEqual(enumerate_completions(args[0], q, capture=False, coverage='explicit_prior_tasks', credit=2)['status'], 'COUNTEREXAMPLE')

    def test_small_deterministic_generated_matrix(self):
        # All completed candidates, not a hand-authored positive schedule.
        checked = 0
        for credit in (1, 2, 3):
            for budget in (64, 128):
                for coverage in ('all_prior_tasks', 'explicit_prior_tasks'):
                    for state, capture in ((False, False), (True, False), (True, True)):
                        ts = [replace(t, states=(A('TR9', 3, 'configuration'),)) if state else t for t in chain(2)]
                        args = setup(ts, credit=credit, budget=budget, coverage=coverage, capture=capture)
                        out = M.propose_async_plans(args[0], args[2], args[3])
                        self.assertEqual(len(out['candidates']), 3, out['stopped'])
                        for candidate in out['candidates']:
                            self.assertEqual(candidate['verification']['status'], 'VALID_UNDER_CONTRACT', candidate)
                            oracle = enumerate_completions(args[0], candidate['plan'], capture=capture, coverage=coverage, credit=credit)
                            self.assertEqual(oracle['status'], 'SAFE_IN_ENUMERATED_MODEL', oracle)
                            checked += 1
        self.assertEqual(checked, 108)

    def test_independent_verifier_not_used_for_step_search(self):
        args = setup(); saved = M.verify_plan
        class Stub:
            def as_dict(self): return {'status': 'UNKNOWN'}
        seen = []
        def verify(p, q, c, ctx):
            seen.append(deepcopy(q))
            self.assertEqual(len([e for e in q['events'] if e['kind'] == 'issue']), len(p['tasks']))
            return Stub()
        M.verify_plan = verify
        try: out = M.propose_async_plans(args[0], args[2], args[3])
        finally: M.verify_plan = saved
        self.assertEqual(len(seen), 3)
        for q in seen: self.assertEqual(V.verify_plan(args[0], q, args[2], args[3]).as_dict()['status'], 'VALID_UNDER_CONTRACT')

    def test_bounds_unknown_effects_real_scope_and_failure(self):
        args = setup()
        for limits in ({'max_steps': 1}, {'max_candidates': 1}):
            out = M.preview_safely(args[0], args[2], args[3], limits=limits)
            self.assertEqual(out['status'], 'BOUNDED_OR_BLOCKED')
            self.assertTrue(out['stopped'])
        for limits in ([], {'max_steps': 0}, {'unexpected': 1}):
            self.assertEqual(M.preview_safely(args[0], args[2], args[3], limits=limits)['status'], 'INVALID_ANALYSIS_BUDGET')
        p = deepcopy(args[0]); p['tasks'][0]['unknown'] = ['scratch']
        ctx = deepcopy(args[3]); ctx['resources']['program_digest'] = C.digest(p)
        self.assertEqual(len(M.propose_async_plans(p, args[2], ctx)['candidates']), 1)
        p = deepcopy(args[0]); p['scope']['target'] = 'tpu -mcpu=bm1690e'; ctx['scope'] = deepcopy(p['scope'])
        ctx['domain'] = 'real'; c = deepcopy(args[2]); c['scope'] = deepcopy(p['scope'])
        self.assertEqual(len(M.propose_async_plans(p, c, ctx)['candidates']), 1)


if __name__ == '__main__':
    unittest.main()
