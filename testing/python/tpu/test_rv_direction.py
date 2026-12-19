# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Two issue directions on the same synthetic definitions. No TVM or SDK."""
import importlib
import unittest
from copy import deepcopy
from itertools import product

from test_rv_order import paired, O, Q, J, pkg
from test_rv_descriptor_order import request

D = importlib.import_module(pkg.__name__ + '.rv_pair_direction')
C = importlib.import_module(pkg.__name__ + '.rv_pair_direction_check')
T = importlib.import_module(pkg.__name__ + '.rv_order_text_check')
S = importlib.import_module(pkg.__name__ + '.rv_pair_subset')


def fixture(reverse=True):
    case = paired()
    case['shape'] = [4, 32]
    load = case['issued'][4]
    load.update(descriptors=[{}, dict(register='TR17', descriptor_args=['17'])])
    if reverse:
        case['groups'][2].reverse()
        case['prefixes'] = [sum(case['groups'][:i+1], []) for i in range(7)]
    return case


class Direction(unittest.TestCase):
    def test_v1_split_is_not_a_wait_only_control(self):
        case = fixture(False)
        split = S._material(case, '0')
        self.assertEqual([len(c['groups']) for c in (case, split)], [7, 8])
        self.assertIn('TR17', case['issued'][4]['fields'])
        self.assertIn('TR9', split['issued'][4]['fields'])
        self.assertEqual(split['issued'][4]['descriptors'][1]['descriptor_args'], ['9'])

    def test_legacy_rejects_reverse(self):
        case = fixture()
        self.assertEqual(O.gated(case, [], 'read', prepare=True)['status'], 'INVALID')
        with self.assertRaises(ValueError):
            T._groups(case, 'G_pre_rev')

    def test_switches(self):
        cfg = request()
        cfg['first_pair_study'] = 'rv-first-pair-test-v1'
        cfg['order_study'].update(route='compare', assumptions=dict.fromkeys(Q.GUARDS, True))
        cfg['direction_study'] = dict(version=C.VERSION, domain='synthetic_test',
            target='cmodel', purpose='ET_REL_ONLY', add_issue_preserves_dma=True,
            no_async_config_writers=True, scope_preserves_configuration=True,
            both_directions_progress=True)
        C.validate_request(cfg)
        for key in cfg['direction_study']:
            bad = deepcopy(cfg)
            bad['direction_study'][key] = 1
            with self.assertRaises(ValueError):
                C.validate_request(bad)
        for key in ('subset_study', 'snapshot_study', 'scope_text'):
            with self.assertRaises(ValueError):
                C.validate_request(dict(cfg, **{key: None}))
        cfg['order_study']['assumptions']['issue_preserves_prepared'] = False
        with self.assertRaises(ValueError):
            C.validate_request(cfg)

    def test_directional_reads(self):
        for reverse, scope in product((False, True), repeat=2):
            case = fixture(reverse)
            frozen = deepcopy(case)
            pair = case['groups'][2]
            for gates, action in (([], 'read'), ([pair], 'read'), ([pair], 'publish')):
                r = O.directional(case, gates, action, parallel=scope)
                self.assertEqual(r['status'], O.VALID)
                self.assertTrue(r['exhaustive'])
                self.assertEqual(r['completion_orders'], 1 if gates else 2)
                ref = J.reference(case, gates, action, r['witnesses'], prepare=True, parallel=scope)
                self.assertEqual({key: r[key] for key in ref}, ref)
                if gates:
                    reads = [x for x in r['witnesses'] if x['action'][0].startswith('read')]
                    self.assertEqual(len(reads), 1 if reverse else 2)
                    for item in reads:
                        self.assertEqual(item['action'][1], pair[1])
                        self.assertEqual(item['blocked'], action == 'read')
                        self.assertNotIn(['publish', pair[0]], item['prefix'])
            self.assertEqual(case, frozen)

    def test_rejection_and_recovery(self):
        case = fixture()
        for fault in ('stale', 'credits', 'alias', 'register', 'late', 'prefix', 'type'):
            bad = deepcopy(case)
            if fault == 'credits':
                bad['credits'] = 1
            if fault == 'alias':
                bad['issued'][4]['dest'] = 'L0'
                bad['issued'][6]['reads'][0] = 'L0'
            if fault == 'register':
                bad['issued'][4]['fields']['TR17'][0] = '9'
            if fault == 'prefix':
                bad['prefixes'][2] = [0, 1, 4, 2]
            if fault == 'late':
                bad['prefixes'].pop()
            edge = [[4, 2]] if fault == 'stale' else []
            r = O.directional(bad, edge, 'read', parallel=1 if fault == 'type' else False)
            self.assertEqual(r['status'], 'INVALID', fault)
        for key in ('max_states', 'max_transitions'):
            limited = O.directional(case, [], 'read', parallel=True, **{key: 1})
            self.assertEqual(limited['status'], 'BOUNDED')
            self.assertFalse(limited['exhaustive'])
        self.assertEqual(O.directional(case, [], 'read', parallel=False)['status'], O.VALID)

    def test_select_only_a_strict_reduction(self):
        for a, b in product((None, [], [4, 2]), (None, [], [2, 4])):
            decision = D.recommend(a, b)
            self.assertFalse(decision['execution_allowed'])
            self.assertEqual(decision['direction'], 'reverse' if a and b == [] else 'original')
        self.assertEqual(D.recommend([4, 2], [], exhaustive=False)['reason'], 'BOUNDED')
        with self.assertRaises(ValueError):
            D.recommend([4, 2], [4, 2])
