# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Synthetic transition checks; these fixtures are not SDK entry evidence."""
from copy import deepcopy
import importlib
import unittest
from test_rv_plan_verify import pkg

P = importlib.import_module(pkg.__name__ + '.rv_counter_period')


def fixture(base=0, bd=0, thresholds=(262143,)*4):
    identity = {'worker': 'w', 'F': 'F', 'F_lifetime': 'allocation-a', 'core': 0,
                'engines': ['BD', 'GDMA'], 'ports': [0, 0], 'engine_lifetimes': ['b', 'g']}
    steps = []
    def add(op, **kw): steps.append(dict(op=op, identity=deepcopy(identity), **kw))
    for i in range(4):
        add('issue_begin', task='t'+str(i), threshold=thresholds[i])
        add('increment'); add('enqueue', task='t'+str(i)); add('issue_end')
        if i % 2:
            add('complete_data', task='t'+str(i-1)); add('complete_data', task='t'+str(i))
            add('wait', targets=[bd, (base+i+1) & P.U32], covers=['t'+str(j) for j in range(i+1)])
    return {'domain': 'synthetic_test', 'identity': identity,
            'initial': {'F': [bd, base], 'completion': [bd, base], 'pending': []}, 'steps': steps}


def reset_fixture():
    x = fixture(thresholds=(1, 262143, 262143, 262143))
    ident = x['identity']
    def step(op, **kw): return dict(op=op, identity=deepcopy(ident), **kw)
    x['steps'][4:4] = [
        step('complete_data', task='t0'), step('reset_drain', targets=[0, 1]),
        step('reset_clear'), step('control_enqueue', engine=0, snapshot_during=[1, 0], snapshot_after=[0, 0]),
        step('control_enqueue', engine=1, snapshot_during=[0, 1], snapshot_after=[0, 0]),
        step('complete_control', engine=0, completion=[0, 1]),
        step('complete_control', engine=1, completion=[0, 0]), step('reset_equal_return', targets=[0, 0])]
    # t0 completed in the old period; it must not complete again after reset.
    del x['steps'][next(i for i,s in enumerate(x['steps']) if i >= 12 and s['op']=='complete_data' and s['task']=='t0')]
    for s in x['steps']:
        if s['op']=='wait':s['targets'][1] -= 1
    return x


class CounterPeriodTests(unittest.TestCase):
    def result(self, x, expected):
        before = deepcopy(x); r = P.check_trace(x)
        self.assertEqual(r['status'], expected, r)
        self.assertEqual(x, before)
        self.assertFalse(r['runtime_entry_proved']); self.assertFalse(r['execution_allowed'])
        return r

    def test_wire_types_at_transition_boundaries(self):
        for op, key, value in [('increment', 'identity', False), ('wait', 'targets', [False, 2.0]),
                               ('issue_end', 'reset_taken', 0), ('complete_control', 'engine', True)]:
            x = reset_fixture() if op == 'complete_control' else fixture()
            step = next(s for s in x['steps'] if s['op'] == op and s.get('engine', 1) == 1)
            if key == 'identity':
                step[key]['core'] = value
            else:
                step[key] = value
            self.result(x, 'INVALID')

    def test_no_reset_normal_interleaving(self):
        r = self.result(fixture(), 'VALID_UNDER_CONTRACT')
        self.assertEqual(r['final_F'], [0, 4]); self.assertEqual(r['final_completion'], [0, 4])
        self.assertEqual(r['waits'][1]['previously_completed'], ['t0', 't1'])

    def test_completion_may_precede_issue_return(self):
        x = fixture(); c = next(s for s in x['steps'] if s.get('task')=='t0' and s['op']=='complete_data')
        x['steps'].remove(c); x['steps'].insert(3, c)
        self.result(x, 'VALID_UNDER_CONTRACT')

    def test_equal_numbers_do_not_cover_old_commands(self):
        x = fixture(); x['initial']['pending'] = ['untracked-old-command']
        self.result(x, 'INVALID')
        x['initial']['pending'] = None; self.result(x, 'UNKNOWN')
        x['initial']['completion'] = [0, 500]; self.result(x, 'INVALID')

    def test_unknown_seed_and_invalid_precedence(self):
        x = fixture(); x['initial']['F'] = [None, None]; x['initial']['completion'] = [None, None]
        for s in x['steps']:s.pop('targets', None)
        self.result(x, 'UNKNOWN')
        x['steps'][-1]['covers'] = ['future']; self.result(x, 'INVALID')

    def test_object_and_lifetime_not_just_number(self):
        for key, value in [('worker','other'), ('F','other'), ('F_lifetime','new'), ('core',1),
                           ('engines',['BD','other']), ('ports',[0,1]), ('engine_lifetimes',['b','new'])]:
            with self.subTest(key=key):
                x=fixture(); x['steps'][-1]['identity'][key]=value; self.result(x,'INVALID')

    def test_equality_not_greater_equal_and_other_counter(self):
        for b,g,t,expected in [(0,8,9,False),(0,9,9,True),(0,10,9,False),
                               (9,1,9,True),(0,P.U32,0,True),(1,0,0,True),
                               (1,0,2,False),(None,2,2,True),(None,2,3,None)]:
            with self.subTest(b=b,g=g,t=t):self.assertIs(P.threshold_branch(b,g,t),expected)
        for x in [fixture(thresholds=(1,)*4), fixture(bd=262143)]:self.result(x,'INVALID')
        x=fixture(base=9,bd=1,thresholds=(9,)*4)
        x['steps'][3]['reset_taken']=True;self.result(x,'INVALID')

    def test_wrap_is_not_monotone_coverage(self):
        self.result(fixture(base=P.U32,bd=1,thresholds=(2,)*4),'INVALID')
        self.result(fixture(base=P.U32,bd=1,thresholds=(100,)*4),'UNKNOWN')
        for v in (-1,1<<32,True):
            x=fixture();x['initial']['F'][0]=v;self.result(x,'INVALID')

    def test_per_issue_threshold_and_unknown(self):
        self.result(fixture(thresholds=(100,2,100,100)),'INVALID')
        self.result(fixture(thresholds=(100,None,100,100)),'UNKNOWN')
        self.result(fixture(thresholds=(100,101,102,103)),'VALID_UNDER_CONTRACT')

    def test_increment_stored_not_enqueued_and_late_enqueue(self):
        x=fixture();x['steps'].pop(2);self.result(x,'INVALID')
        x=fixture();x['steps'][2],x['steps'][3]=x['steps'][3],x['steps'][2];self.result(x,'INVALID')
        x=fixture();x['steps'][1]['snapshot']=[0,0];self.result(x,'INVALID')

    def test_data_completion_increments_not_sets_target(self):
        x=fixture(base=7)
        next(s for s in x['steps'] if s['op']=='complete_data')['completion']=[0,1]
        self.result(x,'INVALID')

    def test_reset_substeps_control_targets_and_late_completion(self):
        r=self.result(reset_fixture(),'VALID_UNDER_CONTRACT')
        self.assertEqual(r['reset_transitions'],1)
        self.assertEqual(r['final_F'],[0,3])
        for op in ('reset_drain','reset_clear','control_enqueue','complete_control','reset_equal_return'):
            x=reset_fixture();x['steps'].remove(next(s for s in x['steps'] if s['op']==op))
            self.result(x,'INVALID')
        x=reset_fixture();next(s for s in x['steps'] if s['op']=='control_enqueue')['snapshot_after']=[1,0]
        self.result(x,'INVALID')
        x=reset_fixture();next(s for s in x['steps'] if s['op']=='complete_control')['completion']=[1,1]
        self.result(x,'INVALID')
        # BD already reads zero, but its pending set-zero command has not
        # executed. Numeric equality cannot establish period coverage.
        x=reset_fixture()
        x['steps'].remove(next(s for s in x['steps'] if s['op']=='complete_control' and s['engine']==0))
        self.result(x,'INVALID')

    def test_no_reset_atomic_alias_or_manual_period(self):
        for op in ('reset_F_only','reset_engine_only','reset_all_at_once','period'):
            x=fixture();x['steps'][4]['op']=op;self.result(x,'INVALID')
        x=fixture();x['steps'][3]['period']='new';self.result(x,'INVALID')
        x=fixture();x['steps'].insert(0,dict(op='unknown_writer',identity=x['identity']))
        self.result(x,'UNKNOWN')

    def test_prefix_and_final_wait(self):
        x=fixture();x['steps'][-1]['covers']=['t2','t3'];self.result(x,'INVALID')
        x=fixture();x['steps'].pop();self.result(x,'INVALID')

    def test_no_declaration_grants_real_right(self):
        for k,v in [('proven',True),('fresh',True),('period','first'),('no_background',True)]:
            x=fixture();x[k]=v;self.result(x,'INVALID')
        x=fixture();x['domain']='real';self.result(x,'INVALID')
        x=fixture();a=P.check_trace(x);a['execution_allowed']=True
        self.result(x,'VALID_UNDER_CONTRACT')

    def test_malformed_transition_and_engine_alias(self):
        x=fixture();x['steps'][0]=None;self.result(x,'INVALID')
        x=fixture();x['identity']['engines']=['same','same']
        for s in x['steps']:s['identity']['engines']=['same','same']
        self.result(x,'INVALID')
        x=fixture();x['identity']['ports']=[True,0];self.result(x,'INVALID')

if __name__=='__main__':unittest.main()
