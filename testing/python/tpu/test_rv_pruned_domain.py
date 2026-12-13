# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
from copy import deepcopy
import unittest

from test_rv_address_feedback import A,V,fixture


class Domain(unittest.TestCase):
    def setUp(self):
        self.s = fixture()
        self.s.update(actual_addresses=[0,64,128,192])
        self.s['allocation_limits']['reserved'] = []
        self.options = dict(version=A.PRUNED_VERSION,max_end=8256,mode='unknown',attempts=4096,replays=2)

    def verify(self,r):
        s = self.s
        return V.verify(r,self.options,s['native_problem'],s['actual_addresses'],
                        s['allocation_limits'],s['allocated_facts'],s['rebound_plan'])

    def generate(self):
        x = A.propose(self.s,self.s['rebound_plan'],self.options)
        self.assertEqual(self.verify(x),x['finalists'])
        return x

    def test_exchange_and_cut(self):
        x = self.generate()
        # All four slots take part. Six locations with one original removed.
        self.assertEqual(x['attempts'],4*5+6*5*5)
        self.assertIn([64,0,128,192],[p for p,c in x['records'] if type(c) is list])
        self.assertTrue(any(8192 in p for p,c in x['records']))
        self.options['max_end'] -= 1
        y = self.generate()
        self.assertEqual(y['attempts'],4*4+6*4*4)
        self.assertEqual(y['records'],[v for v in x['records'] if 8192 not in v[0]])
        self.options.update(max_end=None,attempts=1)
        z = self.generate()
        self.assertTrue(z['limited'])
        self.assertEqual(z['domain']['unvisited'],z['domain']['retained']-1)

    def test_empty_and_bad_reference(self):
        self.options['max_end'] = 255
        with self.assertRaises(ValueError):
            self.generate()
        self.s['actual_addresses'] = [0,16384,32768,32832]
        self.options['max_end'] = 32896
        x = self.generate()
        self.assertEqual(x['attempts'],0)
        self.assertEqual(x['domain']['retained'],0)

    def test_recompute_cost_and_charge(self):
        self.s['allocation_limits']['reserved'] = [[8192,8256]]
        x = self.generate()
        self.assertTrue(x['rejected']['reserved'])
        for fn in (lambda p:p['domain']['owner_points'][0][1].pop(),
                   lambda p:p['domain'].update(original=1),
                   lambda p:p['domain'].update(submitted=[0]),
                   lambda p:p['records'].pop(0),
                   lambda p:p['rejected'].pop('reserved'),
                   lambda p:p.update(attempts=False),
                   lambda p:p['shortlist'].update(largest_free=[1])):
            bad = deepcopy(x)
            fn(bad)
            with self.assertRaises((ValueError,IndexError)):
                self.verify(bad)

    def test_pairwise_bank_not_total(self):
        self.s['actual_addresses'] = [0,64,128,16384]
        self.options['max_end'] = 32896
        x = self.generate()
        # Swap which pair shares a bank without raising the pair count.
        for values,reason in x['records']:
            if values == [0,64,16448,16384]:
                self.assertEqual(reason,'extra_intra_add')
                break
        else:
            self.fail('missing test vector')
