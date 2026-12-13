# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Synthetic fixture for the second placement pass. No saved private inputs."""
from copy import deepcopy
import importlib
import unittest

from test_rv_mixed import pkg

A = importlib.import_module(pkg.__name__+'.rv_address_feedback')
V = importlib.import_module(pkg.__name__+'.rv_address_feedback_check')


def fixture():
    def operand(i):
        return dict(owner=i,space='LMEM',shape=[4,32],region=[[0,4],[0,32]],dtype='float16')
    facts = dict(operations=[
        dict(operation='tl.tpu.copy',accesses=[dict(space='GMEM'),operand(1)]),
        dict(operation='tl.tpu.add',accesses=[operand(0),operand(2),operand(3)])],
        allocations=[dict(shape=[4,32]) for _ in range(4)])
    q = dict(load_tr={'task':17},events=[dict(kind=k) for k in ('issue','issue','wait')])
    p = dict(capacity=262144,bank_size=16384,alignment=64,buffers=[dict(size=64) for _ in range(4)])
    return dict(rebound_plan=q,native_problem=p,allocation_limits=dict(budget=256,reserved=[[0,64]]),
                actual_addresses=[64,128,16384,32768],actual_native_by_binding={},
                allocated_facts=facts,C_check=dict(waits=[dict(after_nodes=2)]))


class AddressFeedback(unittest.TestCase):
    def setUp(self):
        self.s = fixture()
        self.options = dict(version=A.VERSION,mode='history',attempts=4096,replays=2)

    def check(self, study):
        s = self.s
        return V.verify(study,self.options,s['native_problem'],s['actual_addresses'],
                        s['allocation_limits'],s['allocated_facts'],s['rebound_plan'])

    def test_address_zero_and_excluded(self):
        study = A.propose(self.s,self.s['rebound_plan'],self.options)
        self.assertTrue(study['rejected']['reserved'])
        for x in self.check(study):
            self.assertNotIn(0,x)
        self.s['allocation_limits']['reserved'] = []
        with self.assertRaises(ValueError):
            self.check(study)
        study = A.propose(self.s,self.s['rebound_plan'],self.options)
        self.assertTrue(any(0 in x and isinstance(c,list) for x,c in study['records']))

    def test_charged_prefix(self):
        self.options['attempts'] = 1
        study = A.propose(self.s,self.s['rebound_plan'],self.options)
        self.assertTrue(study['limited'])
        self.assertEqual(self.check(study),[])
        self.assertEqual(study['attempts'],1)

    def test_scores_and_budgets(self):
        q = self.s['rebound_plan']
        original = deepcopy(self.s)
        study = A.propose(self.s,q,self.options)
        self.assertEqual(self.s,original)
        self.assertTrue(self.check(study))
        for k,v in [('attempts',True),('mode','real'),('replays',5),('execution_allowed',True)]:
            with self.assertRaises(ValueError):
                A.validate({**self.options,k:v})
        bad = deepcopy(study)
        bad['records'][0][1] = 'no_space'
        with self.assertRaises(ValueError):
            self.check(bad)
        study['finalists'][0][0] += 64
        with self.assertRaises(ValueError):
            self.check(study)
