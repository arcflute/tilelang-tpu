# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Rotation, resource constraints and drained per-consumer loads."""
import random
import unittest
from importlib import import_module

from test_rv_panel_iterations import example, loops, panel, waves
from test_rv_plan_verify import pkg

search = import_module(pkg.__name__ + '.rv_stream_resource_search')


def proposals(tiles, **kwargs):
    return search.propose('gemm', [2048]*3, 4, tiles, native=True,
                          max_proposals=512, beam=12, **kwargs)


class Selection(unittest.TestCase):
    def test_order(self):
        tiles = [(h, w, 2048) for h in (128, 256) for w in (256, 512)]
        a = proposals(tiles)
        self.assertEqual(a['shortlist'], proposals(tiles[::-1])['shortlist'])
        rows = a['proposals'][:]
        pure, receipt = search.select(rows, 12, comparison=True)
        self.assertTrue(all(x['delta'] == 0 for x in receipt['seats']))
        self.assertEqual(set(tuple(x['effective']) for x in pure),
                         {(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)})
        self.assertTrue(receipt['aliases'])
        for i in range(32):
            random.Random(i).shuffle(rows)
            self.assertEqual(a['shortlist'], search.select(rows, 12)[0])
            self.assertEqual(pure, search.select(rows, 12, comparison=True)[0])

    def test_grid(self):
        a = proposals([(128, 256, 2048)], available=(1, 1, 1))
        self.assertTrue(all(not any(r['effective']) for r in a['shortlist']))
        groups = {}
        for r in a['proposals']:
            k = search._structure(r, True)
            groups.setdefault(k, set()).add(search._structure(r, False))
        self.assertGreater(max(map(len, groups.values())), 1)

    def test_drain(self):
        g = example(5)
        g['n_pipeline'] = loops.schedule_iterations(g, versions=2, after_nt=4)
        seq = list(search.accesses(g, 0))
        spec = dict(local=1, tr=1, gr=1)
        with self.assertRaises(ValueError):
            search.intervals(seq, dict(spec, tr=0))
        intervals = search.intervals(seq, spec)
        self.assertEqual([r['classes'][0] for r in intervals], [0, 1, 0, 1, 0])
        seq[intervals[-1]['issue']]['consumers'] = []
        with self.assertRaises(ValueError):
            search.intervals(seq, spec)

    def test_reload(self):
        for turns in (1, 3, 5, 8):
            g = panel.panel_graph('gemm', (2048, 512*turns, 2048), (256, 256, 2048),
                                  4, 2, cluster=(4, 1), keep='X', defer=True,
                                  cache='reload', direct=True)
            waves.arrange(g, 4, 1)
            g['output_leases'] = panel.output_leases(g, 4, 4)
            (policy,) = loops.proposals(g)
            g['n_pipeline'] = loops.schedule_iterations(g, **policy)
            with self.assertRaises(ValueError):
                loops.schedule_iterations(g, versions=2, after_nt=2)
            for r in range(4):
                events = list(search.accesses(g, r))
                loads = [e for e in events if e['kind'] == 'weight']
                self.assertEqual(len(loads), turns*4)
                self.assertEqual(len({e['issue'] for e in loads}), turns*4)
                self.assertTrue(all(len(e['consumers']) == 1 for e in loads))
                self.assertEqual(sum(e['drain'] for e in events), turns)


class Feedback(unittest.TestCase):
    def test_refinement(self):
        picks = proposals([(256, 256, 2048)])['shortlist']
        parent = next(p for p in picks if p['options']['groups'] == 2)
        a = dict(parent, physical='first', durations=[3, 1], phase='B1')
        b = dict(picks[-1], physical='second', durations=[2, 6], phase='B1')

        def run(*obs):
            return search.refine_window('gemm', [2048]*3, 4, obs, native=True, limit=2)
        rows = run(a, b)
        self.assertEqual(rows, run(b, a))
        self.assertEqual(rows['shortlist'][0]['parent'], 'first')
        for values in ((a, a), (a, dict(b, phase='D')), (a, dict(b, durations=[1])),
                       (a, dict(b, durations=[1, True]))):
            with self.assertRaises(ValueError):
                run(*values)

    def test_typed_refinement(self):
        for op in ('w8a16', 'bias_silu'):
            [x] = search.propose(op, [2048]*3, 4, [(128, 256, 2048)], native=False,
                                 max_proposals=48, beam=1)['shortlist']
            parent = dict(x, physical='linked', phase='B1', durations=[1, 2, 3])
            r = search.refine_window(op, [2048]*3, 4, [parent], native=False, limit=2)
            self.assertTrue(r['shortlist'])
            for y in r['shortlist']:
                self.assertNotIn('binding', y['options'])
