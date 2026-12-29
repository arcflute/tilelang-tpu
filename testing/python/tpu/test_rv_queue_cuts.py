# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent producer placements within an existing physical wave."""
from importlib import import_module
import unittest
from test_rv_plan_verify import pkg

typed = import_module(pkg.__name__ + '.rv_stream_panel_typed')
check = import_module(pkg.__name__ + '.rv_stream_panel_check')


def lower(op='w8a16', width=3, **kwargs):
    if op == 'w8a16':
        kwargs.update(assembly='vector')
    return typed.lower_panels(op, 'mcuta', [512, 256*width, 2048], [128, 256, 2048],
                              1, 1, keep='X', cluster=[4, 1], order='row',
                              wave=4, ahead=1, defer=True, merge=4, **kwargs)


class CutTests(unittest.TestCase):
    def test_split(self):
        for n in [1, 2, 3, 4, 5, 8]:
            p, _ = lower(width=n, window=dict(fetch_after=1, scale_after=2,
                                             dequant_after=3, prepare_before_store=True))
            w = p['engine_window']
            self.assertEqual(w['schema'], 2)
            self.assertEqual(len(set(map(tuple, w['sequence']))), len(w['sequence']))
            for turn in range(n-1):
                prev = 0
                counts = {}
                for j, i in w['sequence']:
                    e = p['nodes'][i]
                    if j == turn and e['engine'] == 'matrix':
                        prev += 1
                    if j == turn+1 and e['engine'] == 'load':
                        counts[e['role']] = prev
                self.assertEqual(counts, dict(W=1, scale=2))
            self.assertEqual(max(j for j, i in w['sequence']), n-1)

    def test_early_use_rejected(self):
        for fetch, scale, cast in [(2, 1, 4), (2, 3, 2), (1, True, 2), (1, 3, 5)]:
            with self.assertRaises(ValueError):
                lower(window=dict(fetch_after=fetch, scale_after=scale, dequant_after=cast,
                                  prepare_before_store=True))

    def test_first_vector(self):
        for d in range(4):
            p, _ = lower('bias_silu', tail_distance=d)
            nodes = [p['nodes'][i] for i in p['order']]
            i = next(i for i, e in enumerate(nodes) if e['engine'] == 'vector' and
                     e['args'] and p['nodes'][e['args'][0]]['engine'] == 'matrix')
            self.assertEqual(sum(e['engine'] == 'matrix' for e in nodes[:i]), d+1)
            check.verify_panels(p)

    def test_none_compatible(self):
        for d, legacy in [(1, True), (3, False)]:
            self.assertEqual(lower('bias_silu', stagger=legacy)[1],
                             lower('bias_silu', tail_distance=d)[1])
        with self.assertRaises(ValueError):
            lower('bias_silu', stagger=True, tail_distance=1)

    def test_replay_split_in_cost_graph(self):
        engine = import_module(pkg.__name__ + '.rv_stream_engine')
        p, _ = lower(window=dict(fetch_after=1, scale_after=2, dequant_after=3,
                                 prepare_before_store=True))
        rows = engine.physical(p, 0)
        self.assertEqual([[e['iteration'], e['id']] for e in rows],
                         p['engine_window']['sequence'])
        engine.task_graph(p, 0)
        p['engine_window']['scale_after'] = 3
        with self.assertRaises(ValueError):
            engine.physical(p, 0)
