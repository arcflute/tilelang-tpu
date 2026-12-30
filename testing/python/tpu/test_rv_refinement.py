# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
import random
import unittest
from importlib import import_module
from test_rv_plan_verify import pkg

ref = import_module(pkg.__name__ + '.rv_stream_refinement')


def point(m, g=2):
    return dict(shape=[2048]*3, tile=[m, 128, 2048], options=dict(groups=g, cluster=[1, 1]))


class Refine(unittest.TestCase):
    def test_residuals(self):
        rows = [dict(spec=point(h), observed=n, forecast=10)
                for h, n in ((128, 15), (256, 10), (512, 5))]
        f = ref.calibrate(rows)
        self.assertEqual(f, ref.calibrate(list(reversed(rows))))
        self.assertLess(ref.project(point(512), 1, f)['cost'], ref.project(point(128), 1, f)['cost'])
        self.assertGreater(ref.project(point(512), 1, f)['weight'], ref.project(point(64), 1, f)['weight'])
        with self.assertRaises(ValueError):
            ref.calibrate(rows + rows)
        for invalid in (None, True, 0, -1, float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                ref.project(point(128), invalid, None)

    def test_stable_selection(self):
        rows = [dict(spec=point(h, g), cost=1) for h in (64, 128, 256, 512) for g in (1, 2, 4)]
        def run(pool):
            return ref.nominate(pool, point(128), None, limit=6)
        chosen = run(rows)
        self.assertEqual(len(chosen), 6)
        self.assertEqual(run([]), [])
        self.assertEqual(run(reversed(rows)), chosen)
        for seed in range(32):
            random.Random(seed).shuffle(rows)
            self.assertEqual(run(rows), chosen)

    def test_narrow_transfer(self):
        tile = [512, 128, 2048]
        old = point(512, 4)
        a, b = [[2048, 1536, 2048], [1536, 2048, 2048]]
        self.assertEqual(ref.transfer(old, a, 4, [tile])[0]['options']['groups'], 4)
        self.assertEqual([r['options']['groups'] for r in ref.transfer(old, b, 4, [tile])], [1])
        self.assertEqual(ref.transfer(old, [1537, 2048, 2048], 4, [tile]), [])
        self.assertEqual(old, point(512, 4))

    def test_feedback_changes_decision(self):
        obs = [dict(spec=point(h), forecast=10, observed=y) for h, y in [(64, 14), (128, 10), (256, 6)]]
        pool = [dict(spec=point(64), cost=10), dict(spec=point(256), cost=10.1)]
        args = (pool, point(128))
        self.assertEqual(ref.nominate(*args, None, limit=1)[0]['spec'], point(64))
        self.assertEqual(ref.nominate(*args, ref.calibrate(obs), limit=1)[0]['spec'], point(256))
