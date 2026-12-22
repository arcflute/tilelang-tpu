# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Task-major ownership, offsets and reduction coverage."""
from copy import deepcopy
from importlib import import_module
import unittest

from test_rv_plan_verify import pkg

scan = import_module(pkg.__name__ + '.rv_stream_scan')


class TaskDomain(unittest.TestCase):
    def test_coverage(self):
        for shape in [(1, 2, 1), (1, 1, 3), (1, 2, 5), (1, 16, 8), (8, 32, 8)]:
            for r in (1, 2, 4):
                for policy in ('block', 'cycle', 'pairs'):
                    g = scan.scan_plan(shape, r, policy)
                    self.assertIn('1+64*task', scan.lower_scan(g, 'sample'))
                    for fault in ('duplicate', 'stride', 'k', 'reorder', 'missing'):
                        f = deepcopy(g)
                        if fault == 'duplicate':
                            f['owners'][-1].append(0)
                        elif fault == 'stride':
                            f['abi'][2]['stride'] += 1
                        elif fault == 'k':
                            f['nodes'][3]['end'] -= 1
                        elif fault == 'missing':
                            f['owners'][0].pop()
                        else:
                            f['abi'].reverse()
                        with self.assertRaises(ValueError):
                            scan.check_scan(f)

    def test_reduction_schedule(self):
        for r in (1, 2, 4):
            for pipe in (True, False):
                p = scan.reduction_control((1, 16, 8), r, pipeline=pipe)
                code = scan.lower_scan(p, 'causal')
                self.assertEqual(code.count('enable_pipeline'), int(pipe))
                if pipe:
                    self.assertLess(code.index('for(int k='), code.index('enable_pipeline'))
                self.assertLess(code.index('tiu::cast(l,'),code.index('dma::load(rhs,'))
                self.assertLess(code.index('tiu::fadd(scan,'), code.index('tiu::fmul(residual,'))
                for key in ('left', 'owner', 'end', 'start', 'version'):
                    q = deepcopy(p)
                    q['reduction']['parts'][2][key] += 1
                    with self.assertRaises(ValueError):
                        scan.lower_scan(q, 'causal')
