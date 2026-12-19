# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Synthetic CPU-only order and lifetime tests."""
import sys
import types
import unittest
from pathlib import Path

pkg = types.ModuleType('pure_joint')
pkg.__path__ = [str(Path(__file__).resolve().parents[3]/'tilelang/engine')]
sys.modules[pkg.__name__] = pkg
from pure_joint import rv_stream_plan as plan
from pure_joint import rv_stream_search as search
from pure_joint import rv_stream_regions as regions

from pure_joint import rv_stream_layout as placement


class Placement(unittest.TestCase):
    def test_fixed_capacity(self):
        names = [v+str(i) for v in 'ABC' for i in range(2)]
        native = dict(alignment=64, bank_size=1024, bank_count=16, capacity=16384,
                      buffers=[dict(name=k, size=1024) for k in names])
        p = plan.schedule(4, 4, True)
        initial = {v:i*1024 for i,v in enumerate(names)}
        scores = placement.ranking(native, p, initial)
        self.assertEqual(len(scores), 720)
        self.assertEqual(len({row[-1] for row in scores}), 720)
        for mode in ['best', 'holdout', 'dispersed', 'spaced', 'compact']:
            got, info = placement.select(native, p, initial, mode)
            self.assertTrue(placement.valid(native, got))
        for bad in (True, -64, 1024, 8193, 16384):
            self.assertFalse(placement.valid(native, dict(initial, A0=bad)))
        self.assertFalse(placement.valid(dict(native, reserved=[(512, 768)]), initial))


class Orders(unittest.TestCase):
    def test_order_space(self):
        old = list(search.legacy_orders())
        self.assertEqual(len(old), 1944)
        frozen = {sum(x, ()) for x in search.independent_orders()}
        self.assertEqual(len(frozen), 13824)
        logical = set(search.all_four())
        self.assertEqual(len(logical), 58158)
        self.assertTrue(frozen.issubset(logical))
        self.assertEqual(search.order_count(4), len(logical))
        self.assertEqual(search.order_count(8), 127302162246)
        self.assertTrue(frozen - set(old))

    def test_scheduling(self):
        base = plan.schedule(4, 4, True)
        for policy, rank in [('serial', 0), ('phases', 111), ('ready', 0)]:
            pick = search.choose(base, policy, rank)
            plan.verify(pick)
            self.assertEqual(sorted(sum(pick['groups'], [])), list(range(16)))
        self.assertEqual([len(g) for g in base['groups']], [2, 3, 4, 4, 2, 1])
        pick['groups'][0].append(2)
        with self.assertRaises(ValueError):
            plan.verify(pick)
        with self.assertRaises(ValueError):
            search.choose(base, 'phases', 13824)

    def test_bounded(self):
        orders, info = search.beam(8, limit=8)
        self.assertLessEqual(len(orders), 8)
        self.assertEqual(info['status'], 'BOUNDED')
        self.assertGreater(info['cut'], 0)
        with self.assertRaises(ValueError):
            search.beam(8, limit=False)


class Partitions(unittest.TestCase):
    def test_coverage(self):
        original = plan.schedule(4, 4, True)
        for pieces in (2, 4):
            for pattern in ('U0', 'U1', 'U2A', 'U2B', 'U3', 'U4', 'U5'):
                part = regions.partition(original, 512, pattern, pieces)
                self.assertEqual(part['events'], sum(part['waves'], []))
                for task in range(16):
                    cols = [x for k, c, n in part['events'] if k == task
                            for x in range(c, c+n)]
                    self.assertEqual(cols, list(range(512)))
                self.assertEqual(part['equivalent_small_tile'], pattern == 'U4')
                self.assertTrue(all(i < j for i,j,*_ in part['edges']))

    def test_invalid_partition(self):
        original = plan.schedule(4, 4, True)
        for width, kind, count in [(64, 'U1', 2), (512, 'U2', 2), (512, 'U4', True),
                                   (-256, 'U3', 2), (512, 'U1', 3)]:
            with self.assertRaises(ValueError):
                regions.partition(original, width, kind, count)
        part = regions.partition(original, 512, 'U1')
        part['waves'][0][0][1] += 64
        obj = dict(plan=original, width=512, cols=2048, regions=part)
        with self.assertRaisesRegex(ValueError, 'region drift'):
            regions.emit_regions(obj, self.fail, False, set())

    def test_schedule_boundaries(self):
        p = plan.schedule(4, 4, True)
        obj = dict(plan=p, width=512, cols=2048, op='sub', starts=list(range(0,4096,1024)),
                   addresses={r+str(i):j*2048+i*1024 for j,r in enumerate('ABC')
                              for i in range(2)}, regions=regions.partition(p,512,'U5'))
        with self.assertRaisesRegex(ValueError, 'descriptor reuse'):
            regions.emit_regions(obj, lambda _: None, True, set())
        text = []
        parts = regions.emit_regions(obj, text.append, True, set(range(len(p['groups']))))
        self.assertEqual(sum(parts['counts']), 24)
        self.assertEqual(sum('rvt_fsub(' in s for s in text), 6)
        self.assertEqual(sum('rvt_sync_i(' in s for s in text), len(p['groups']))
        self.assertTrue(any('131072,2048,2048,1' in s for s in text))


if __name__ == '__main__':
    unittest.main()
