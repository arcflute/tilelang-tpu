# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
from copy import deepcopy
import importlib
from itertools import product
import unittest

from test_rv_address_feedback import A, V, fixture
from test_rv_mixed import pkg

X = importlib.import_module(pkg.__name__+'.rv_execution_edges')


class TailBudget(unittest.TestCase):
    def setUp(self):
        self.s = fixture()
        self.s['actual_addresses'] = [0,64,128,192]
        self.s['allocation_limits']['reserved'] = []
        self.q = self.s['rebound_plan']
        self.o = dict(version=A.TAIL_VERSION,mode='unknown',attempts=4096,replays=2,max_end=8256)

    def audit(self, result):
        s = self.s
        return V.verify(result,self.o,s['native_problem'],s['actual_addresses'],
                        s['allocation_limits'],s['allocated_facts'],self.q)

    def test_prefix_and_boundary(self):
        for end in (256,8255,8256,16448,None):
            for attempts,replays in ((1,1),(4096,1),(4096,2)):
                self.o.update(max_end=end,attempts=attempts,replays=replays)
                result = A.propose(self.s,self.q,self.o)
                shortlist = self.audit(result)
                self.assertLessEqual(len(shortlist),replays)
                for x in shortlist:
                    self.assertLessEqual(max(x)+64,end or self.s['native_problem']['capacity'])
                self.assertTrue(result['limited'])  # all four owners are involved
                self.assertEqual(result['attempts'],attempts)
        self.o['max_end'] = 255
        with self.assertRaises(ValueError):
            A.propose(self.s,self.q,self.o)

    def test_no_borrowed_ranking(self):
        result = A.propose(self.s,self.q,self.o)
        self.assertTrue(self.audit(result))
        for k in ('proposals','duplicates','largest_free','untested_improvements'):
            bad = deepcopy(result)
            bad['shortlist'][k] = False
            with self.assertRaises(ValueError):
                self.audit(bad)
        self.o['max_end'] -= 1
        with self.assertRaises(ValueError):
            self.audit(result)
        self.s['allocation_limits']['reserved'] = [[8192,8256]]
        self.o['max_end'] += 1
        with self.assertRaises(ValueError):
            self.audit(result)
        self.assertGreater(A.propose(self.s,self.q,self.o)['rejected']['reserved'],0)

    def test_pre_increment_bound(self):
        # One writer, pre-increment tag and a completely drained previous cut.
        for d,write,read,old,floor in product((1,3),range(4),range(4),(0,1),(0,1)):
            a = [(1,0,write,d),(0,read,0,1)]
            table = {(1,i,'W'):old for i in (0,1)}
            target = list(X.history_steps(a,table,(floor,0)))[1]
            self.assertEqual(target,max(floor,d if write & read else old if read else 0))
            self.assertLessEqual(target,d)
        for ops,floor in [([(1,0,1,3),(1,0,1,4),(0,1,0,1)],0),
                          ([(1,0,1,3),(0,1,0,1)],4)]:
            self.assertGreater(list(X.history_steps(ops,{},(floor,0)))[-1],3)
        for k in ('delivered','comparable'):
            conditions = dict(comparable=True,delivered=True,enabled=True,normal=True,closed=True)
            conditions[k] = None
            self.assertEqual(X.relation(3,3,3,{},**conditions)[0],'UNKNOWN')

    def test_limit_applies_even_outside_renamed_subset(self):
        self.o.update(max_end=1)
        with self.assertRaisesRegex(ValueError, 'end limit'):
            V.verify_choice(dict(trials=[],selected='baseline',reason='outside_v2_projection'),
                            dict(shadow=self.s), {}, self.o)
