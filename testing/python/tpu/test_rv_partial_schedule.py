# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Order and destination checks for the explicit scan reduction schedule."""
import unittest
from copy import deepcopy
from importlib import import_module

from test_rv_plan_verify import pkg
scan = import_module(pkg.__name__ + '.rv_stream_scan')


class Partials(unittest.TestCase):
    def test_buffers_and_accumulation(self):
        for parallel in (False, True):
            for work in (1, 2, 4):
                g = scan.reduction_control((1, 16, 8), work, pipeline=parallel, explicit=True)
                text = scan.lower_scan(g, 'schedule')
                self.assertEqual(text.count('tiu::fadd(scan,scan,partial'), 4)
                for i in range(4):
                    self.assertEqual(text.count(f'tiu::fmm2(partial{i},left{i},right{i},'), 1)
                self.assertEqual(text.index('tiu::cast(left1') < text.index('tiu::fmm2(partial0'),
                                 parallel)
                for pos in range(8):
                    bad = deepcopy(g)
                    del bad['reduction']['issues'][pos]
                    with self.assertRaises(ValueError):
                        scan.check_scan(bad)
                for j in range(7):
                    bad = deepcopy(g)
                    prev = bad['reduction']['issues']
                    prev[j], prev[j+1] = prev[j+1], prev[j]
                    with self.assertRaises(ValueError):
                        scan.check_scan(bad)

    def test_implicit_loop(self):
        g = scan.reduction_control((1, 2, 1), 1, pipeline=True)
        self.assertNotIn('issues', g['reduction'])
        self.assertIn('ppl::enable_pipeline()', scan.lower_scan(g, 'retained'))
        with self.assertRaises(ValueError):
            scan.reduction_control((1, 2, 1), 1, pipeline=True, explicit=1)
