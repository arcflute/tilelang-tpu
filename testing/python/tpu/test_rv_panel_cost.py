# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Small checked schedules with known traffic and resource bounds."""
import importlib
import unittest

from test_rv_mixed import pkg

cost = importlib.import_module(pkg.__name__+'.rv_stream_panel_cost')
panels = importlib.import_module(pkg.__name__+'.rv_stream_panels')
hier = importlib.import_module(pkg.__name__+'.rv_stream_hierarchy')


class PanelCostTest(unittest.TestCase):
    def test_domains(self):
        unit = dict(launch=7, setup=3, issue=1, load=8, store=5, stride=4, startup=9,
                    vector=6, matrix=1, wait=2, unaligned=1, turn=1)
        for op in ('gemm', 'bias_silu', 'w8a16'):
            graph = panels.panel_graph(op, (256, 512, 256), (64, 128, 64), 2, 2,
                                       cluster=(2, 1), keep='X')
            for model in ('private', 'combined', 'directional', 'fluid'):
                a = cost.timeline(graph, unit, model)
                self.assertEqual(a['bytes']['X'], 256*256*2)
                self.assertEqual(a['bytes']['Y'], 256*512*2)
                for r, windows in enumerate(a['windows']):
                    for e, (i, start, end, _) in zip(panels.expand(graph, r), windows, strict=True):
                        self.assertLessEqual(start, end)
                        self.assertEqual(e['issue'], i)
                        self.assertTrue(all(windows[j][2] <= start for j in e['deps']))
                for scale in (4, 12):
                    b = cost.timeline(graph, {k: v*scale for k, v in unit.items()}, model)
                    self.assertEqual(a['cost']*scale, b['cost'])

    def test_fluid(self):
        same = dict(setup=0, issue=0, turn=0, stride=0, unaligned=0, load=1, store=1,
                    startup=0, launch=0, wait=0)
        plan = panels.panel_graph('gemm', (256, 128, 128), (128, 128, 128), 2, 2)
        v = cost.timeline(plan, same, 'fluid')
        self.assertEqual(v['rank'], [2*3*128*128*2]*2)
        shifted = cost.timeline(plan, same, 'fluid', shifts=[0, 10**6])
        self.assertEqual(shifted['rank'], [3*128*128*2, 10**6+3*128*128*2])

    def test_ties(self):
        xs = [dict(family=k, estimate=c, implementation=v) for k, c, v in
              [('load', 101, 1), ('load', 100, 2), ('load', 100, 2), ('convert', 101, 3)]]
        items, info = cost.frontier(xs, 2, .01)
        self.assertEqual([i['implementation'] for i in items], [2, 3])
        self.assertEqual(info['unique'], 3)
        self.assertTrue(info['bounded'])

    def test_prefix(self):
        d = dict(ownership=dict(tiles=[[0, 1, 2, 3]]), events=[[i, 0, 128] for i in range(16)])
        self.assertEqual(len(hier.prefix_events(d, 2)), 8)
        for bad in (-1, True, 4, 5):
            with self.assertRaises(ValueError):
                hier.prefix_events(d, bad)
        d['events'].pop(3)
        with self.assertRaises(ValueError):
            hier.prefix_events(d, 2)
