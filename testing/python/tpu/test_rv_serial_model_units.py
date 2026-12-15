# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""No compiler or model needed."""
import struct
import unittest
from unittest.mock import patch
from test_rv_serial_objects import static_request, Q, check, producer, pkg
import importlib
from rv_serial_projection import project


class ModelUnits(unittest.TestCase):
    def test_distinct_source_purpose(self):
        cfg = static_request()
        cfg['order_study']['version'] = Q.MODEL_UNIT_VERSION
        with self.assertRaises(ValueError):
            Q.validate(cfg)
        cfg['order_study']['format'] = 'TEST_SOURCE'
        Q.validate(cfg)
        self.assertNotEqual(check.MODEL, check.MODEL_TEST)
        for bad in [dict(target='pcie'), dict(route='compare'), dict(execution_allowed=True),
                    dict(format='ET_REL'), dict(version=Q.ET_REL_VERSION), dict(domain='real')]:
            with self.assertRaises(ValueError):
                Q.validate(dict(cfg, order_study=dict(cfg['order_study'], **bad)))

    def test_no_partial_export(self):
        preview = importlib.import_module(pkg.__name__+'.rv_mixed_preview')
        for state in ('BOUNDED', 'INVALID', 'UNSUPPORTED'):
            with patch.object(producer, 'describe_model_pair',
                              return_value=dict(status=state, reason='test', pair={'x': {}})):
                out = preview._model_pair(None, None, [], ())
            self.assertEqual(out['status'], state)
            self.assertNotIn('pair', out)
            self.assertIs(out['SAFE_TO_RUN'], False)
            self.assertIs(out['execution_allowed'], False)

    def test_reject_source_substitution(self):
        preview = importlib.import_module(pkg.__name__+'.rv_mixed_preview')
        with patch.object(producer, 'describe_model_pair', return_value=dict(status='OBSERVED', pair={})):
            out = preview._model_pair(None, None, [], ())
        self.assertEqual(out['status'], 'INVALID')
        self.assertNotIn('pair', out)

    @staticmethod
    def example(early=False, swap=False):
        def tile(offset):
            return [dict(op='rvt_dma_ld', parameters=[['A', offset], 0]),
                    dict(op='rvt_dma_ld', parameters=[['B', offset], 4]),
                    dict(op='rvt_fadd', parameters=[4, 0, 8] if swap else [0, 4, 8]),
                    dict(op='rvt_dma_st', parameters=[8, ['C', offset]])]
        ops = tile(0)+tile(4)
        if early:
            ops.insert(2, ops.pop(4))
        return ops

    def simulate(self, ops):
        inputs = {'A': struct.pack('<4e', 1, 2, 7, 8), 'B': struct.pack('<4e', 2, 4, 1, 2)}
        return project(ops, inputs, rows=1, columns=4, width=2)

    def test_late_reuse_is_possible(self):
        data, faults = self.simulate(self.example())
        self.assertEqual(faults, [])
        self.assertEqual(struct.unpack('<4e', data), (3., 6., 8., 10.))

    def test_prefetch_clobber(self):
        data, faults = self.simulate(self.example(early=True))
        self.assertEqual(faults[0], (2, 'overwrite', 0, ('A', 0), ('A', 4)))
        self.assertEqual(struct.unpack('<4e', data), (9., 12., 8., 10.))

    def test_equal_sum_wrong_roles(self):
        data, faults = self.simulate(self.example(swap=True))
        self.assertEqual(data, self.simulate(self.example())[0])
        self.assertEqual(faults[0][1], 'source')

    def test_missing_source(self):
        ops = self.example()
        ops[0]['parameters'][0][1] = 2
        with self.assertRaisesRegex(ValueError, 'offset'):
            self.simulate(ops)


class HostExit(unittest.TestCase):
    @staticmethod
    def record(data):
        return dict(status=0, complete=True, tree_empty=True,
                    stderr_bytes=len(data), numeric_match=True)

    def test_failure_cannot_be_whitelisted(self):
        from rv_serial_review import review_exit
        data = b'init\nhelper failed\n'
        with self.assertRaisesRegex(ValueError, 'failure at line 2'):
            review_exit(self.record(data), data, (b'init', b'helper failed'))

    def test_unknown_or_partial_log(self):
        from rv_serial_review import review_exit
        for data in (b'unreviewed\n', b'partial'):
            with self.assertRaises(ValueError):
                review_exit(self.record(data), data)
        with self.assertRaises(ValueError):
            review_exit(self.record(b'trace\n'), b'')

    def test_require_both_channels(self):
        from rv_serial_review import review_exit
        data = b'ok\n'
        review_exit(self.record(data), data, (b'ok',))
        for change in (dict(complete=False), dict(status=False), dict(numeric_match=False),
                       dict(tree_empty=None), dict(stderr_bytes=True)):
            with self.assertRaises(ValueError):
                review_exit(dict(self.record(data), **change), data, (b'ok',))
