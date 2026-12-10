# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""M4 candidates consumed by M5, without importing a compiler or runtime."""
from copy import deepcopy
import importlib
import unittest
from unittest.mock import patch
from test_rv_async_proposals import setup, M
from test_rv_plan_verify import C, pkg

B = importlib.import_module(pkg.__name__ + '.rv_backend_mapping')


def rebind(preview, index):
    """Negative tests deliberately refresh receipts, never semantics."""
    c = preview['candidates'][index]
    c['binding'] = C.digest([preview['input_fingerprints'], index, c['strategy'], c['plan']])


class CandidateMappingTests(unittest.TestCase):
    def setUp(self):
        self.p, _, self.c, self.ctx = setup()
        self.preview = M.propose_async_plans(self.p, self.c, self.ctx)

    def run_preview(self, preview=None):
        return B.describe_candidates(self.p, self.c, self.ctx, self.preview if preview is None else preview)

    def test_automatic_distinct_candidates_consumed_independently_and_pure(self):
        args = [self.p, self.c, self.ctx, self.preview]
        before = deepcopy(args)
        out = self.run_preview()
        self.assertEqual(out, self.run_preview())
        self.assertEqual(args, before)
        self.assertEqual(len(out['candidates']), 3)
        self.assertGreater(len({x['plan_digest'] for x in out['candidates']}), 1)
        for index, row in enumerate(out['candidates']):
            self.assertEqual(row['index'], index)
            self.assertEqual(row['plan_check']['status'], 'VALID_UNDER_CONTRACT')
            self.assertEqual(row['mapping_check']['semantic_admission'], 'SYNTHETIC_ONLY')
            self.assertEqual(row['mapping_check']['checked_event_plan']['events'],
                             [{k:v for k,v in e.items() if k in ('kind','task','rule','covers','allocation')}
                              for e in self.preview['candidates'][index]['plan']['events']])
            self.assertEqual(row['implementation_match']['status'], 'NOT_A_REAL_C_CHECK')
            self.assertFalse(row['applied_to_IR'])

    def test_cached_success_does_not_hide_rebound_wrong_value(self):
        p = deepcopy(self.preview)
        p['candidates'][1]['plan']['allocations']['x/v1']['native']['address'] = 0
        p['candidates'][1]['verification'] = {'status':'VALID_UNDER_CONTRACT'}
        p['candidates'][1]['retention'] = 'contract_valid'
        rebind(p, 1)
        out = self.run_preview(p)
        self.assertEqual(out['candidates'][1]['plan_check']['status'], 'INVALID')
        self.assertIn('wrong_value_or_version', str(out['candidates'][1]['plan_check']['violations']))
        self.assertEqual(out['candidates'][2]['plan_check']['status'], 'VALID_UNDER_CONTRACT')

    def test_receipts_bind_current_source_order_and_plan(self):
        for kind in ('source','plan','order','domain','scope'):
            with self.subTest(kind=kind):
                p,c,ctx,preview = deepcopy([self.p,self.c,self.ctx,self.preview])
                if kind == 'source': p['tasks'][0]['origin'] += '-other'
                if kind == 'plan': preview['candidates'][0]['plan']['events'].pop()
                if kind == 'order': preview['candidates'].reverse()
                if kind == 'domain': ctx['domain'] = 'real'
                if kind == 'scope': ctx['scope']['code_id'] = 'other-code'
                out = B.describe_candidates(p,c,ctx,preview)
                self.assertTrue(out['status'] == 'CANDIDATE_ANALYSIS_REJECTED' or
                                any(x['status']=='INVALID' for x in out['candidates']))

    def test_single_candidate_exception_preserves_other_results(self):
        original = B.describe_mapping
        def fail_one(p,q,*args,**kw):
            if C.digest(q) == C.digest(self.preview['candidates'][0]['plan']):
                raise RuntimeError('injected mapping failure')
            return original(p,q,*args,**kw)
        with patch.object(B,'describe_mapping',side_effect=fail_one):
            out = self.run_preview()
        self.assertEqual(out['candidates'][0]['status'], 'ANALYSIS_FAILED')
        self.assertTrue(all(x['status']=='CHECKED' for x in out['candidates'][1:]))

    def test_recomputed_receipt_is_not_program_or_domain_proof(self):
        p,c,ctx,preview = deepcopy([self.p,self.c,self.ctx,self.preview])
        p['tasks'][0]['origin'] += '-different-program'
        preview['input_fingerprints'] = [C.digest(x) for x in (p,c,ctx)]
        for i in range(3): rebind(preview,i)
        out = B.describe_candidates(p,c,ctx,preview)
        self.assertTrue(all(x['plan_check']['status']=='INVALID' for x in out['candidates']))
        ctx['domain']='real'
        preview['input_fingerprints'] = [C.digest(x) for x in (p,c,ctx)]
        for i in range(3): rebind(preview,i)
        out = B.describe_candidates(p,c,ctx,preview)
        self.assertIn('domain_mismatch',str(out['diagnostics']))

    def test_malformed_empty_stopped_and_budget_results_are_distinct(self):
        p = deepcopy(self.preview); p['candidates'][1] = None
        out = self.run_preview(p)
        self.assertEqual([x['status'] for x in out['candidates']], ['CHECKED','INVALID','CHECKED'])
        p = deepcopy(self.preview); p['candidates'] = []
        self.assertEqual(self.run_preview(p)['status'], 'NO_CANDIDATES')
        p = M.propose_async_plans(self.p,self.c,self.ctx,max_steps=1)
        out = self.run_preview(p)
        self.assertEqual(len(out['candidates']), 1)
        self.assertTrue(out['stopped'])
        p = deepcopy(self.preview); p['candidates'] *= 2
        out = self.run_preview(p)
        self.assertIn('budget_exhausted', str(out))
        self.assertEqual(out['unprocessed_count'], 6)
        p = M.preview_safely(self.p,self.c,self.ctx,limits={'unknown':True})
        self.assertEqual(self.run_preview(p)['proposal_status'], 'INVALID_ANALYSIS_BUDGET')

    def test_missing_resource_unknown_and_invalid_wins(self):
        ctx = deepcopy(self.ctx); ctx['resources']['outstanding_commands'] = C.fact()
        preview = M.propose_async_plans(self.p,self.c,ctx)
        out = B.describe_candidates(self.p,self.c,ctx,preview)
        self.assertEqual(out['candidates'][0]['plan_check']['status'], 'UNKNOWN')
        preview['candidates'][0]['plan']['events'].insert(0, {'kind':'issue','task':'not-a-task'})
        rebind(preview, 0)
        out = B.describe_candidates(self.p,self.c,ctx,preview)
        self.assertEqual(out['candidates'][0]['plan_check']['status'], 'INVALID')

    def test_shared_configuration_not_fixed_by_separate_data(self):
        from test_rv_plan_verify import A, access, task
        tasks = [task('w0',[access('x',2,0)],state='TR0'),task('w1',[access('y',2,64)],state='TR0')]
        p,_,c,ctx = setup(tasks=tasks,budget=128,capture=False)
        preview = M.propose_async_plans(p,c,ctx)
        self.assertTrue(all(x['verification']['structural_metrics']['peak_in_flight_tasks']==1 for x in preview['candidates']))
        q = preview['candidates'][0]['plan']; waits = [e for e in q['events'] if e['kind']=='wait']
        q['events'] = [e for e in q['events'] if e['kind']!='wait'] + waits
        rebind(preview,0)
        out = B.describe_candidates(p,c,ctx,preview)
        self.assertEqual(out['candidates'][0]['plan_check']['status'], 'INVALID')
        self.assertTrue(out['candidates'][0]['binding_comparison']['configuration_uses'][1]['prior_issues_without_declared_covering_wait'])


if __name__ == '__main__': unittest.main()
