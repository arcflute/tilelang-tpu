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

    def test_independent_operands(self):
        for width in (16, 32, 64):
            plan = scan.scan_plan((1, 2, 1), 1, step=width)
            code = scan.lower_scan(plan, 'scan')
            self.assertNotIn('rhs=x.sub_view', code)
            self.assertEqual(code.count('tiu::fmm2(scan,'), 64//width)
            if width < 64:
                self.assertEqual(code.count('dma::load(rhs,'), 64//width)
                for k in range(0, 64, width):
                    self.assertIn(f'task*64+{k},0,0', code)
            for field in ('coeff_columns', 'x_rows', 'version', 'placement', 'x_pitch_bytes'):
                bad = deepcopy(plan)
                bad['operands'][-1][field] = None
                with self.assertRaises(ValueError):
                    scan.lower_scan(bad, 'scan')
            del plan['operands']
            with self.assertRaises(ValueError):
                scan.lower_scan(plan, 'scan')

    def test_projected_compact_reduction(self):
        from rv_scan_operands import inspect_split

        def shape(c, w):
            return 1 << 48 | c << 32 | 1 << 16 | w

        def issue(family, op, dest, left=0, right=0):
            return (family << 52 | op << 20 | dest << 47 | left << 39 | right << 7, 0)

        def projection(lhs=64, rhs=256, gap=32, xstep=32, update=100):
            stream = [issue(165, 60, 15)]
            for k in range(2):
                for i, (ty, base, c, w) in enumerate([
                    (0x1000, lhs, 64, 32), (0x1000, rhs, 32, 64),
                    (0x2000, 512+4*k*gap, 64, 32), (0x2000, 1024, 64, 64)
                ], 8):
                    stream.extend([(0xe00c05b+i*128, ty << 48 | base),
                                   (0xe30c05b+i*128, shape(c, w))])
                stream.extend([(0xe20c05b, 0x1010 << 48 | k*xstep*128),
                               (0xe60c05b, shape(32, 64)),
                               issue(170, 44, 8, 10), issue(224, 32, 9),
                               issue(165, update if k else 56, 11, 8, 9)])
            return stream

        self.assertEqual(len(inspect_split(projection(), [0], 32, 0)), 2)
        for args in [dict(lhs=32), dict(rhs=1 << 18), dict(gap=0), dict(xstep=0),
                     dict(update=56), dict(rhs=64)]:
            with self.assertRaises(ValueError):
                inspect_split(projection(**args), [0], 32, 0)
