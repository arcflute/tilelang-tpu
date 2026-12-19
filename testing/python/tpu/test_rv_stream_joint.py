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
from pure_joint.rv_stream_paired import paired_scores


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


    def test_reviewed_replay(self):
        native = dict(alignment=64, bank_size=1024, bank_count=4, capacity=4096,
                      buffers=[dict(name='a', size=1024)])
        def replay(mode):
            if mode == 'best':
                raise ValueError('native rejection')
            return dict(addresses={'a':0}, problem=native, layout={'policy':mode},
                        execution_allowed=False), mode
        record, module, trace = placement.reviewed_choice(
            replay, lambda p, m: True if m == 'compact' else 1)
        self.assertEqual(module, 'compact')
        self.assertEqual(len(trace), 3)
        self.assertFalse(record['execution_allowed'])
        with self.assertRaisesRegex(ValueError, 'no validated placement'):
            placement.reviewed_choice(replay, lambda p, m: False)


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


class Ranking(unittest.TestCase):
    def test_anchor_and_rebinding(self):
        catalog = {k:dict(op='sub', variant=k, width=256, cols=1024, entry='e'+k,
                          sha256=k*64) for k in 'PG'}
        def row(i, label, ticks):
            datum = catalog[label]
            return dict(block=i, request_id=str(i)+label, session=label+str(i),
                        op='sub', elapsed_ns=ticks, clock_ns=[5,7,5+ticks,1],
                        phase='score', label=label, module_sha256=datum['sha256'],
                        variant=label, entry=datum['entry'], tile_w=256, view=1024,
                        experiment='test', bdf='mock', host_sha256='host', clock='local',
                        cores='1', ab_sha256='ab', ref_sha256='ref', runtime_sha256='fake',
                        domain='simulated')
        blocks = [[row(i,'P',100),row(i,'G',n)] for i,n in enumerate([80,90,120],1)]
        result = paired_scores(catalog, blocks, 'P')
        self.assertEqual(result[0]['label'], 'G')
        self.assertEqual(result[0]['win'], 2)
        self.assertEqual(result[1]['cost'], 0)
        with self.assertRaises(ValueError):
            paired_scores(catalog, blocks[:-1]+[blocks[-1][:1]], 'P')
        for key, val in [('op','add'), ('session','P1'), ('request_id','2G'),
                         ('clock_ns',[True,10,105,1]), ('module_sha256','G'*64),
                         ('bdf','another'), ('ref_sha256','other')]:
            broken = [[dict(x) for x in block] for block in blocks]
            broken[2][0][key] = val
            with self.assertRaises(ValueError):
                paired_scores(catalog, broken, 'P')


if __name__ == '__main__':
    unittest.main()
