# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Engine window invariants. No target runtime is needed."""
import unittest
import random
from copy import deepcopy
from importlib import import_module

from test_rv_panel_iterations import panel, waves, loops
from test_rv_plan_verify import pkg

engine = import_module(pkg.__name__ + '.rv_stream_engine')
typed = import_module(pkg.__name__ + '.rv_stream_panel_typed')


def matrix(width=4, epochs=1, early=True, carry=True):
    p = panel.panel_graph('gemm', [2048*epochs, 512*width, 2048],
                          [256, 256, 2048], 4, 2, cluster=[4, 1],
                          direct=True, keep='X', defer=True)
    waves.arrange(p, 4, 1)
    p['output_leases'] = panel.output_leases(p, 4, 4)
    p['n_pipeline'] = loops.schedule_iterations(
        p, versions=2, after_nt=1 if early else None, tail_window=carry)
    return p


def w8(count, window):
    return typed.lower_panels('w8a16', 'engine', [1024, 256*count, 2048],
                              [128, 256, 2048], 2, 2, cluster=[4, 1],
                              keep='X', order='row', wave=4, merge=4, defer=True,
                              assembly='vector', window=window)


class EngineTests(unittest.TestCase):
    def test_column_order_uses_m_as_inner_loop(self):
        p = panel.panel_graph('gemm', [384, 512, 2048], [128, 256, 2048], 1, 1,
                              cluster=[1, 1], order='column', keep='W', defer=True)
        rows = engine.task_graph(p, 0)['events']
        matrix_ops = [r for r in rows if r['kind'] == 'matrix']
        self.assertEqual([(r['epoch'], r['iteration']) for r in matrix_ops],
                         [divmod(i, 3) for i in range(6)])
        self.assertEqual([r['box'] for r in matrix_ops], p['clusters'][0])
        self.assertEqual([r['phase'] for r in matrix_ops],
                         ['startup', 'steady', 'drain'] * 2)

    def test_head_boundary(self):
        for width in (2, 3, 4, 5, 8):
            for early in (False, True):
                for carry in (False, True):
                    p = matrix(width, 2, early, carry)
                    for r in range(4):
                        v = loops.iteration_events(p, r, p['n_pipeline'])
                        self.assertEqual(sum(e['drain'] for e in v), 2*width)
                        for i in range(2):
                            seq = [e for e in v if e['epoch'] == i]
                            weights = [
                                e for e in seq if e['kind'] == 'weight']
                            self.assertEqual(len(weights), width)
                            self.assertTrue(all(len(e['consumers']) == 4 for e in weights))
                            for j in range(1, width):
                                nt = weights[j]['consumers'][0]
                                drain = next(e['issue'] for e in seq if e['drain'] and e['iteration'] == j-1)
                                self.assertEqual(nt < drain, carry)
                                self.assertNotEqual(v[nt]['slot'], v[weights[j-1]['consumers'][0]]['slot'])

    def test_illegal_overlap(self):
        p = matrix()
        policy = deepcopy(p['n_pipeline'])
        policy['sequence'].append(policy['sequence'][-1])
        with self.assertRaises(ValueError):
            loops.iteration_events(p, 0, policy)
        with self.assertRaises(ValueError):
            loops.schedule_iterations(p, versions=1, tail_window=True)
        with self.assertRaises(ValueError):
            matrix(1)

    def test_turns(self):
        for n in (1, 2, 3, 4, 5, 8):
            for cut, dq in ((None, False), (4, False), (4, True), (2, True)):
                graph, src = w8(n, dict(fetch_after=cut, prepare_before_store=dq))
                self.assertEqual(src.count('tiu::fmm2('), n*4)
                self.assertEqual(src.count('tiu::fmul('), n)
                self.assertEqual(src.count('dma::store('), n)
                rows = engine.physical(graph, 1)
                self.assertTrue(all(len(z['consumers']) == 4 for z in rows if z['kind'] == 'dequant'))
                matrices = [e for e in rows if e['engine'] == 'matrix']
                for m in matrices:
                    self.assertEqual(rows[m['deps'][1]]['iteration'], m['iteration'])
                self.assertTrue(all(len(e['deps']) == 4 for e in rows if e['engine'] == 'store'))
                self.assertTrue(engine.task_graph(graph, 0)['backend_waits_unknown'])

    def test_fence(self):
        g = engine.task_graph(matrix(), 1)
        self.assertEqual(sum(e['kind'] == 'store' for e in g['events']), 4)
        self.assertEqual(sum(e['kind'] == 'wait' for e in g['events']), 4)
        for e in g['events']:
            if e.get('readers'):
                self.assertLess(e['last'], e['release'])

    def test_invalid_window(self):
        for arg in [dict(fetch_after=0), dict(distance=2), dict(prepare_before_store=True)]:
            with self.assertRaises(ValueError):
                w8(4, arg)
        graph, _ = w8(3, dict(fetch_after=2))
        graph['engine_window']['sequence'].pop()
        with self.assertRaises(ValueError):
            engine.task_graph(graph, 1)

    def test_selection(self):
        rates = dict(load=1, store=2, vector=5, matrix=0.001, wait=1,
                     config=3, setup=5, issue=2, launch=3)
        p, _ = w8(3, {})
        scenarios = [dict(rates=rates, shared=v, duplex=v, prefix=not v) for v in (True, False)]
        rows = []
        for spec in engine.windows(p):
            graph = dict(p, engine_window=spec)
            rows.append((spec, [engine.task_graph(graph, 0)]))
        self.assertEqual(engine.nominate([], scenarios, 1), [])
        expected = engine.nominate(rows, scenarios, 3)
        self.assertEqual(min(v['regret'] for v in engine.nominate(rows, scenarios, len(rows))),
                         expected[0]['regret'])
        for seed in range(32):
            random.Random(seed).shuffle(rows)
            self.assertEqual(expected, engine.nominate(rows+rows[:1], scenarios, 3))

    def test_limits_and_bound(self):
        rates = dict(load=1, store=2, vector=5, matrix=0.001, wait=1,
                     config=3, setup=5, issue=2, launch=3)
        s = [dict(rates=rates)]
        p = matrix(3)
        res = engine.evaluate([(i, p) for i in range(3)], s, beam=1, max_proposals=2)
        self.assertTrue(res['truncated'])
        self.assertEqual(res['attempts'], 2)
        self.assertFalse(res['allocation_verified'])
        g = engine.task_graph(p, 0)
        out = engine.simulate([g], rates)
        self.assertEqual(out['limits'][0]['turns'], 3)
        self.assertEqual(len(out['limits'][0]['intervals']), 2)
        self.assertGreaterEqual(out['cost'], out['service_floor'])
        with self.assertRaises(ValueError):
            engine.task_graph(p, 0, linked=[(0, 0)])

    def test_scenario_equivalence(self):
        rates = dict(load=2, store=2, vector=5, matrix=0.001, wait=1,
                     config=3, setup=5, issue=2, launch=3)
        plans = [matrix(4, early=x, carry=False) for x in (False, True)]
        traces = [[engine.task_graph(p, r) for r in range(4)] for p in plans]
        seq = [engine.simulate(g, rates, prefix=True) for g in traces]
        self.assertAlmostEqual(seq[0]['cost'], seq[1]['cost'])
        self.assertNotEqual(seq[0]['windows'], seq[1]['windows'])

    def test_split_window(self):
        p = panel.panel_graph('gemm', [2048]*3, [128, 256, 1024], 4, 2,
                              cluster=[4, 1], keep='X', defer=True)
        for cut in (1, 2, 3):
            r = engine.reduction_window(p, cut)
            self.assertEqual(r['order'].index(r['second']), 9+cut)
            pos = {node: i for i, node in enumerate(r['order'])}
            for node in p['nodes']:
                self.assertTrue(all(pos[d] < pos[node['id']] for d in node['args']))
        for bad in (0, 4, True, 1.5):
            with self.assertRaises(ValueError):
                engine.reduction_window(p, bad)
        n = next(v for v in p['nodes'] if v['kind'] == 'accumulate_nt')
        n['args'].pop()
        with self.assertRaises(ValueError):
            engine.reduction_window(p, 2)

    def test_automatic_panels(self):
        scene = [dict(rates=dict(load=1, store=2, vector=5, matrix=.01, wait=1,
                                 config=3, setup=5, issue=2, launch=3))]
        for op in ('gemm', 'bias_silu', 'w8a16'):
            tiles = [(128, 256, 2048), (128, 128, 2048)]
            def rank(t, **kw):
                return engine.explore(op, [1024, 1536, 2048], 2, t, scene,
                                      groups=[2], beam=4, **kw)
            a = rank(tiles)
            self.assertTrue(a['selected'])
            self.assertEqual(a, rank(reversed(tiles)))
            self.assertTrue(rank(tiles, max_proposals=4)['truncated'])
            if op == 'gemm':
                self.assertEqual(rank(tiles, capacity=256)['selected'], [])
                for item in a['selected']:
                    options = item['options']['options']
                    if options['n_pipeline']['after_nt'] is not None:
                        self.assertEqual(set(options['binding'].values()), {1})
