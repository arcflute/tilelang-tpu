# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent ready choices, panel pressure and structural coverage."""
from copy import deepcopy
from importlib import import_module
import random
import unittest

from test_rv_plan_verify import pkg

gr = import_module(pkg.__name__ + '.rv_stream_granularity')
rd = import_module(pkg.__name__ + '.rv_stream_ready')
it = import_module(pkg.__name__ + '.rv_stream_iterations')
en = import_module(pkg.__name__ + '.rv_stream_engine')
q = import_module(pkg.__name__ + '.rv_stream_queue')
typed = import_module(pkg.__name__ + '.rv_stream_panel_typed')


def story(op='gemm', turns=4):
    return gr.graph(op, next(s for s in gr.structures(
        op, [2048, turns*256, 2048], heights=[256], widths=[128], depths=[2048])
        if s['options']['groups'] == 2 and s['options']['cluster'] == [4, 1]))


def profile(depth):
    return dict(schema=1, rates=dict(config=.1, setup=.2, issue=.1, launch=0,
                matrix=1.e-7, load=2.e-5, store=1.e-6, vector=1.e-5, wait=.1),
                depth={s: depth for s in ('matrix', 'load', 'store', 'vector')})


class Ready(unittest.TestCase):
    def test_exact_small_window(self):
        g = story()
        p = rd.propose(g, [profile(2)], beam=32)
        self.assertEqual(p['status'], 'complete')
        # Independent enumeration. A single load can follow any product or
        # output cast or follow the combined store and its synchronous drain.
        expected = [(i, None) for i in range(1, 5)]+[(4, i) for i in range(1, 5)]+[(None, None)]
        seen = [(v['options']['after_nt'], v['options'].get('after_round')) for v in p['proposals']]
        self.assertCountEqual(seen, expected)
        costs = []
        for v in p['proposals']:
            t = it.schedule_iterations(g, **v['options'])
            self.assertEqual(t['versions'], 2)
            tasks = {x['index']: x for x in p['events']}
            costs.append(q.replay([q._project(tasks, v['order'])], profile(2))['cost'])
        self.assertEqual(costs[0], min(costs))
        self.assertEqual(rd.propose(g, [profile(2)], budget=3)['proposals'], [])

    def test_recurring_preparation(self):
        for n in (2, 3, 4, 5, 8):
            g = story(turns=n)
            rows = it.schedule_iterations(g, versions=2, after_nt=4, after_round=3)
            self.assertEqual(len(rows['sequence']), 4+10*n)
            self.assertEqual(max(j for j, _ in rows['sequence']), n-1)
            for bad in (0, 5, True, -1):
                with self.assertRaises(ValueError):
                    it.schedule_iterations(g, versions=2, after_nt=4, after_round=bad)
        with self.assertRaises(ValueError):
            rd.propose(story(turns=1), [profile(2)])

    def test_typed_dependencies(self):
        for op in ('bias_silu', 'w8a16'):
            g = story(op, 3)
            result = rd.propose(g, [profile(2)], beam=4)
            self.assertTrue(result['proposals'])
            for v in result['proposals']:
                seq = en.prepare(g, **v['options'])
                self.assertEqual(len(seq['sequence']), len(set(map(tuple, seq['sequence']))))
                bad = deepcopy(v['options'])
                bad['motion'][-1] = bad['motion'][0]
                with self.assertRaises(ValueError):
                    en.prepare(g, **bad)

    def test_geometry_and_load_counts(self):
        for op in ('gemm', 'w8a16', 'bias_silu'):
            s = gr.geometry_features(story(op))
            self.assertEqual(s['matrix'], 16)
            self.assertEqual(s['store_rows'], 1024)
            self.assertEqual(s['traffic']['X'], 16*1024**2)
            self.assertEqual(s['traffic']['Y'], 4*1024**2)
            self.assertEqual(s['accumulator_bytes'], 4*256*128*4)
            if op == 'w8a16':
                self.assertEqual(s['traffic']['scale'], 512)

    def test_grid_diversity(self):
        v = [dict(spec=s, cost=1) for s in gr.structures(
            'gemm', [2048]*3, widths=(256,), depths=(2048,)) if s['options']['keep'] == 'X']
        ref = gr.shortlist(v, 12)
        self.assertEqual({x['spec']['tile'][0] for x in ref}, {64, 128, 256, 512})
        self.assertEqual(gr.shortlist([], 12), [])
        self.assertEqual(gr.shortlist(reversed(v), 12), ref)
        for seed in range(32):
            random.Random(seed).shuffle(v)
            self.assertEqual(gr.shortlist(v, 12), ref)

    def test_unjoined_stores(self):
        for op in ('w8a16', 'bias_silu'):
            s = next(s for s in gr.structures(op, [2048, 768, 2048], heights=[256],
                                               widths=[128], depths=[2048])
                     if s['options']['groups'] == 2 and s['options']['cluster'] == [4, 1]
                     and s['options']['wave'] == 4 and s['options']['merge'] == 1
                     and s['options']['keep'] == 'X')
            g = gr.graph(op, s)
            events, _, _ = rd.window(g)
            stores = [e for e in events if e['kind'] == 'store']
            self.assertEqual(len(stores), 8)
            self.assertTrue(all(len([p for k, p in e['edges'] if k == 'value']) == 1 for e in stores))
            self.assertEqual(len(set(p for e in stores for k, p in e['edges'] if k == 'value')), 8)
            batch = rd.propose(g, [profile(2)], beam=4)
            for plan in batch['proposals']:
                doc, _ = typed.lower_panels(op, 'separate', s['shape'], s['tile'], 4,
                                            window=plan['options'], **s['options'])
                self.assertEqual(plan['sequence'], gr.digest(doc['engine_window']['sequence']))
