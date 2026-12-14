# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
from copy import deepcopy
import importlib
import unittest

from test_rv_address_feedback import fixture, pkg

P = importlib.import_module(pkg.__name__+'.rv_role_layout')
V = importlib.import_module(pkg.__name__+'.rv_role_layout_check')


class Roles(unittest.TestCase):
    def setUp(self):
        self.s = fixture()
        self.s['allocation_limits']['reserved'] = []
        self.opt = dict(version=V.VERSION, attempts=4096, replays=1,
                        reference='serial', baseline='base', plan=P.digest(self.s['rebound_plan']),
                        equalities=[[2,0,32768],[0,2,64],[1,3,16384]], max_end=32832)

    def verify(self, table):
        s = self.s
        return V.verify(table,self.opt,s['native_problem'],s['actual_addresses'],
                        s['allocation_limits'],s['allocated_facts'],s['rebound_plan'])

    def run_case(self):
        table = P.propose(self.s,self.opt)
        self.assertEqual(self.verify(table),table['finalists'])
        return table

    def test_permutation_and_zero(self):
        table = self.run_case()
        self.assertEqual(table['attempts'],513)
        self.assertEqual(table['rejected'],{'overlap':3})
        self.assertIn([32768,0,64,16384],[v for v,c in table['records'] if isinstance(c,list)])
        self.assertEqual(table['finalists'],[[32768,8192,64,16384]])

    def test_reservation_and_limit(self):
        self.s['allocation_limits']['reserved'] = [[8192,8256]]
        table = self.run_case()
        self.assertEqual(table['rejected']['reserved'],1)
        self.assertEqual(table['finalists'][0][1],8256)
        self.opt['max_end'] -= 1
        with self.assertRaises(ValueError):
            self.run_case()

    def test_bound_and_billing(self):
        self.opt.update(attempts=1,replays=0)
        table = self.run_case()
        self.assertEqual(table['attempts'],1)
        self.assertEqual(table['finalists'],[])
        self.assertEqual(V.disposition(table,self.opt),'BOUNDED')
        self.opt['attempts'] = 0
        self.assertFalse(self.run_case()['records'])

    def test_corrupted_order_fee_or_winner(self):
        valid = self.run_case()
        for fn in (lambda z:z['records'].reverse(), lambda z:z.update(domain=512),
                   lambda z:z.update(winner=0),lambda z:z['records'].pop(),
                   lambda z:z.update(attempts=True),lambda z:z.update(rejected={}),
                   lambda z:z['records'][0][1].__setitem__(0,False),
                   lambda z:z['finalists'][0].__setitem__(1,64)):
            z = deepcopy(valid)
            fn(z)
            with self.assertRaises(ValueError):
                self.verify(z)

    def test_conflicts_and_false_equality(self):
        self.opt['equalities'][0][2] = 64
        self.assertFalse(self.run_case()['finalists'])
        self.opt['equalities'][0] = [2,2,128]
        with self.assertRaises(ValueError):
            self.run_case()
        self.opt['equalities'][0] = [2,0,False]
        with self.assertRaises(ValueError):
            self.run_case()

    def test_restricted_request(self):
        req = dict(version=V.VERSION,roles='inputs',attempts=4,replays=1)
        V.validate(req)
        for args in ({'roles':'addresses'},{'attempts':True},{'replays':2},{'real':True}):
            with self.assertRaises(ValueError):
                V.validate(dict(req,**args))
