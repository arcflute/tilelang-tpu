# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Only a checked, single-pair comparison may request separate test sources."""
import importlib
import unittest
from copy import deepcopy

from test_rv_descriptor_order import request, Q, pkg

check = importlib.import_module(pkg.__name__+'.rv_first_pair_check')


def study():
    cfg = request()
    cfg['first_pair_study'] = check.VERSION
    cfg['order_study'].update(route='compare', assumptions=dict.fromkeys(Q.GUARDS, True))
    return cfg


class FirstPair(unittest.TestCase):
    def test_preserve_serial_scope(self):
        Q.validate(request())
        with self.assertRaises(ValueError):
            check.validate_request(dict(request(), first_pair_study=check.VERSION))
        check.validate_request(study())

    def test_no_authority_or_other_arms(self):
        for patch in (dict(first_pair_study=True), dict(snapshot_study={}),
                      dict(layout_study=None), dict(scope_text=False), dict(scenario='P1')):
            with self.assertRaises(ValueError):
                check.validate_request(dict(study(), **patch))
        bad = study()
        bad['order_study']['execution_allowed'] = True
        with self.assertRaises(ValueError):
            check.validate_request(bad)

    def test_require_prepared_state_contract(self):
        for key in Q.GUARDS:
            cfg = study()
            cfg['order_study']['assumptions'][key] = 1
            with self.assertRaises(ValueError):
                check.validate_request(cfg)

    def test_spare_is_conditional(self):
        cfg = study()
        pool = cfg['descriptor_pool']
        for field in ('occupied', 'reserved', 'excluded'):
            altered = deepcopy(cfg)
            altered['descriptor_pool'][field] = pool['registers']
            with self.assertRaises(ValueError):
                check.validate_request(altered)
        pool['registers'] = [17]
        check.validate_request(cfg)
        pool['registers'] = [True]
        with self.assertRaises(ValueError):
            check.validate_request(cfg)

    def test_purpose_is_disjoint(self):
        legacy = importlib.import_module(pkg.__name__+'.rv_serial_objects_check')
        self.assertEqual(4, len({check.SERIAL, check.OBJECT, legacy.MODEL, legacy.MODEL_TEST}))
        self.assertIn('!defined(TILELANG_RV_OBJECT_ONLY)', check.OBJECT)
        self.assertIn('defined(TILELANG_RV_OBJECT_ONLY)', check.SERIAL)
