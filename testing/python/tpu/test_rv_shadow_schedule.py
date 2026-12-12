# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Standard-library event-gate tests. Synthetic mechanism tests, not SDK facts."""
from copy import deepcopy
import importlib
import unittest
from test_rv_async_proposals import setup, generated
from test_rv_plan_verify import pkg, C, A, task, access

V=importlib.import_module(pkg.__name__+'.rv_shadow_schedule_check')


class EventConsumerChecks(unittest.TestCase):
    def setUp(self):
        tasks=[]
        for i in range(2):
            tasks.extend([task('load'+str(i),[A('A',1,'GMEM',((i*4,(i+1)*4),)),access('x',2)],state='GR'),
                          task('store'+str(i),[access('x',1),A('C',2,'GMEM',((i*4,(i+1)*4),))],state='GR')])
        self.p,_,self.c,self.ctx=setup(tasks=tasks,coverage='all_prior_tasks',capture=True)
        self.q=generated((self.p,None,self.c,self.ctx))['plan']

    def test_control_requires_explicit_all_prior(self):
        make = importlib.import_module(pkg.__name__+'.rv_async_proposals').propose_async_plans
        q = make(self.p, self.c, self.ctx)['candidates'][0]['plan']
        self.assertEqual(V.check_events(self.p, q, self.c, self.ctx)['status'], 'VALID_UNDER_CONTRACT')
        q['events'][-1].pop('coverage_model')
        self.assertEqual(V.check_events(self.p, q, self.c, self.ctx)['status'], 'UNKNOWN')
        c = deepcopy(self.c)
        c['waits']['all']['coverage'] = 'explicit_prior_tasks'
        self.assertNotIn('coverage_model', make(self.p, c, self.ctx)['candidates'][0]['plan']['events'][-1])

    def test_automatic_plan_rechecked_pure_and_deterministic(self):
        args=[self.p,self.q,self.c,self.ctx];old=deepcopy(args)
        a=V.check_events(*args);b=V.check_events(*args)
        self.assertEqual(a,b);self.assertEqual(args,old)
        self.assertEqual(a['status'],'VALID_UNDER_CONTRACT')
        self.assertEqual(a['waits'][-1]['covers'],a['issue_order'])

    def test_wait_is_exact_prefix_not_caller_list(self):
        for mutate in ('duplicate','future','missing','no_final','unknown','separated'):
            with self.subTest(mutate=mutate):
                q=deepcopy(self.q);wait=next(e for e in q['events'] if e['kind']=='wait')
                if mutate=='duplicate':wait['covers'].append(wait['covers'][0])
                elif mutate=='future':wait['covers'].append('not-issued')
                elif mutate=='missing':wait['covers'].pop()
                elif mutate=='no_final':q['events'].pop()
                elif mutate=='unknown':q['events'].insert(0,{'kind':'hidden-op'})
                else:q['events'][0],q['events'][1]=q['events'][1],q['events'][0]
                self.assertEqual(V.check_events(self.p,q,self.c,self.ctx)['status'],'INVALID')

    def test_unknown_does_not_mask_invalid_or_gain_real_permission(self):
        c=deepcopy(self.c);c['facts']['configuration_capture_at_issue']=C.fact()
        self.assertEqual(V.check_events(self.p,self.q,c,self.ctx)['status'],'UNKNOWN')
        q=deepcopy(self.q);q['events'].insert(0,{'kind':'issue','task':'absent'})
        self.assertEqual(V.check_events(self.p,q,c,self.ctx)['status'],'INVALID')
        ctx=deepcopy(self.ctx);ctx['domain']='real'
        self.assertNotEqual(V.check_events(self.p,self.q,self.c,ctx)['status'],'VALID_UNDER_CONTRACT')

    def test_credits_and_capture_are_separate_from_storage(self):
        c=deepcopy(self.c);c['facts']['configuration_capture_at_issue']['value']=False
        self.assertEqual(V.check_events(self.p,self.q,c,self.ctx)['status'],'INVALID')
        ctx=deepcopy(self.ctx);ctx['resources']['outstanding_commands']['value']=1
        self.assertEqual(V.check_events(self.p,self.q,self.c,ctx)['status'],'INVALID')

    def test_bounded_and_malformed_events(self):
        q=deepcopy(self.q);q['events']*=40
        self.assertEqual(V.check_events(self.p,q,self.c,self.ctx)['status'],'INVALID')
        q=deepcopy(self.q);q['events']=[]
        self.assertEqual(V.check_events(self.p,q,self.c,self.ctx)['status'],'INVALID')

if __name__=='__main__':unittest.main()
