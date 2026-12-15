# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Compare suffix optimization with exhaustive choice. No native dependency."""
import importlib
import unittest
from itertools import product

from test_rv_order import pkg, Q
from test_rv_descriptor_order import request

P = importlib.import_module(pkg.__name__+'.rv_pair_subset')
V = importlib.import_module(pkg.__name__+'.rv_pair_subset_check')


def config():
    cfg = request()
    cfg['order_study'] = dict(version=Q.VERSION, route='serial', domain='synthetic_test')
    site = dict(edge='free', progress=True, disjoint_state=True, late_write_safe=True)
    cfg['subset_study'] = dict(version=V.VERSION, domain='synthetic_test', frontier=False,
                               serial=dict.fromkeys(Q.SERIAL_GUARDS, True),
                               policies=[dict(sites=[site], credits=2, uses=1, lifetime='once')])
    return cfg


class Subsets(unittest.TestCase):
    def test_all_classes(self):
        counts = []
        for size in (1,1,2,4):
            count = 0
            for letters in product('FBUX',repeat=size):
                for available in sorted({0,1,size}):
                    self.assertEqual(V.optimum(letters,available), P.select(letters,available))
                    count += 1
            counts.append(count)
        self.assertEqual(counts,[8,8,48,768])

    def test_later_and_nonadjacent(self):
        self.assertEqual(P.select('BFBF', 1), '0100')
        self.assertEqual(P.select('BFBF', 4), '0101')
        self.assertEqual(P.select('UUUF', 4), '0001')
        self.assertEqual(P.select('BBBB', 4), '0000')

    def test_late_independent_of_preparation(self):
        cfg = config()
        Q.validate(cfg)
        V.validate(cfg)
        policy = cfg['subset_study']['policies'][0]
        site = policy['sites'][0]
        self.assertEqual(P._choose(policy)['mask'],'1')
        for value, kind in ((None,'U'),(False,'X')):
            site['late_write_safe'] = value
            self.assertEqual(P._choose(policy)['classes'], kind)
            self.assertEqual(P._choose(policy)['mask'],'0')
        site['issue_preserves_prepared'] = False
        with self.assertRaises(ValueError):
            V.validate(cfg)

    def test_explicit_return(self):
        cfg = config()
        policy = cfg['subset_study']['policies'][0]
        policy['sites'] *= 2
        policy['uses'] = 2
        with self.assertRaises(ValueError):
            V.validate(cfg)
        policy['lifetime'] = 'per_group'
        V.validate(cfg)
        self.assertEqual(P._choose(policy)['mask'],'11')
        policy['credits'] = 1
        self.assertEqual(P._choose(policy)['mask'],'00')

    def test_bad_resources(self):
        for key,bad in [('uses',True),('uses',-1),('credits',3),('lifetime','unknown')]:
            cfg = config()
            cfg['subset_study']['policies'][0][key] = bad
            with self.assertRaises(ValueError):
                V.validate(cfg)

    def test_serial_contract(self):
        cfg = config()
        cfg['subset_study']['serial']['complete_visible_released'] = False
        with self.assertRaises(ValueError):
            V.validate(cfg)

    def test_no_spare_when_unknown(self):
        for key in ('disjoint_state','progress','late_write_safe'):
            cfg = config()
            p = cfg['subset_study']['policies'][0]
            p['sites'][0].update({key:None})
            self.assertEqual(V.expected(p,1)['mask'], '0')
            self.assertEqual(P._choose(p), V.expected(p,1))

    def test_actual_no_evidence_submission(self):
        cfg = config()
        cfg['subset_study']['domain'] = 'actual'
        with self.assertRaises(ValueError):
            V.validate(cfg)
        cfg['subset_study'] = dict(domain='actual',version=V.VERSION)
        V.validate(cfg)
        with self.assertRaises(ValueError):
            V.validate(dict(cfg, scope_text='fake'))

    def test_no_unsolicited_counterfactual(self):
        cfg = config()
        cfg['subset_study']['frontier'] = True
        with self.assertRaises(ValueError):
            V.validate(cfg)
