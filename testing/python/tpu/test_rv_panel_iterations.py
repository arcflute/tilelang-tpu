# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Offline tests for the boundary between a panel and the next N panel."""
from copy import deepcopy
from importlib import import_module
import unittest

from test_rv_plan_verify import pkg

panel = import_module(pkg.__name__ + '.rv_stream_panels')
waves = import_module(pkg.__name__ + '.rv_stream_waves')
loops = import_module(pkg.__name__ + '.rv_stream_iterations')


def example(count, op='gemm', wave=4, merge=4, rows=1, ahead=0):
    p = panel.panel_graph(op, (rows*2048, count*512, 2048), (128, 256, 2048),
                          4, 2, cluster=(8, 1), keep='X', defer=True,
                          assembly='vector' if op == 'w8a16' else None)
    waves.arrange(p, wave, ahead)
    if merge > 1:
        p['output_leases'] = panel.output_leases(p, merge, merge)
        if op != 'gemm':
            p['join_source'] = 'typed-subview'
    return p


class Iterations(unittest.TestCase):
    def test_history_and_rank(self):
        for n in (1, 2, 3, 4, 5, 8):
            p = example(n, rows=2)
            for pos in (None, 4, 6, 8):
                policy = loops.schedule_iterations(p, versions=2, after_nt=pos)
                for rank in range(4):
                    q = loops.iteration_events(p, rank, policy)
                    self.assertEqual(len(q), 16+n*2*19)
                    for e in q:
                        j = e['iteration']
                        if e['kind'] == 'weight':
                            self.assertEqual(len(e['consumers']), 8)
                            self.assertEqual(e['rect'][0], 256*((rank % 2)*n+j))
                            self.assertEqual(e['version'], j % 2)
                            if j >= 2:
                                old = q[e['previous']]
                                self.assertEqual((old['epoch'], old['iteration']),
                                                 (e['epoch'], j-2))
                                self.assertLessEqual(old['release_boundary'], e['wait_before'])
                        if e['kind'] == 'activation':
                            self.assertEqual(len(e['consumers']), n)
                        if e['kind'] == 'overwrite_nt':
                            x, w = (q[i] for i in e['inputs'])
                            self.assertEqual((x['epoch'], w['epoch'], w['iteration']),
                                             (e['epoch'], e['epoch'], j))
                            self.assertEqual((x['rect'][:2], w['rect'][:2]),
                                             (e['rect'][:2], e['rect'][2:4]))
                        if e['drain']:
                            self.assertEqual(len(e['inputs']), 4)
                            self.assertEqual(e['rect'][1]-e['rect'][0], 512)
                    self.assertTrue(q[-1]['drain'])

    def test_positions_and_search(self):
        p = example(5)
        paths = set()
        for cfg in loops.proposals(p):
            ev = loops.iteration_events(p, 0, loops.schedule_iterations(p, **cfg))
            paths.add(tuple((e['iteration'], e['kind']) for e in ev))
            for i, e in enumerate(ev):
                if e['kind'] == 'weight' and e['iteration']:
                    pos = cfg['after_nt']
                    self.assertEqual(sum(z['engine'] == 'matrix' for z in ev[:i]),
                                     (e['iteration']-1)*8+(pos or 8))
                    if pos == 4:
                        self.assertTrue(ev[i-1]['drain'])
                    if pos == 8:
                        self.assertEqual(ev[i+1]['kind'], 'round')
        self.assertEqual(len(paths), 9)

    def test_wave_independence(self):
        for a in (0, 1, 8):
            p = example(3, wave=2, merge=2, ahead=a)
            x = loops.schedule_iterations(p, versions=2, after_nt=2)
            self.assertEqual(p['waves']['ahead'], a)
            self.assertEqual(x['distance'], 1)
            self.assertEqual(len(loops.iteration_events(p, 3, x)), 8+3*21)

    def test_more_than_one_family(self):
        for op in ('bias', 'bias_silu', 'w8a16'):
            p = example(3, op)
            for k in (4, 6, 8):
                policy = loops.schedule_iterations(p, versions=2, after_nt=k)
                q = loops.iteration_events(p, 2, policy)
                for e in q:
                    if e['engine'] in ('matrix', 'vector', 'view'):
                        for j in e['inputs']:
                            if q[j]['kind'] != 'activation':
                                self.assertEqual(q[j]['iteration'], e['iteration'])
                self.assertEqual(sum(e['drain'] for e in q), 6)

    def test_fail_closed(self):
        p = example(3)
        for count, pos in ((1, 3), (3, None), (2, 0), (2, 9), (2, True), (True, None)):
            with self.assertRaises(ValueError):
                loops.schedule_iterations(p, versions=count, after_nt=pos)
        policy = loops.schedule_iterations(p, versions=2, after_nt=6)
        for i in (0, -1, -5):
            wrong = deepcopy(policy)
            wrong['sequence'][i][0] += 1
            with self.assertRaises(ValueError):
                loops.iteration_events(p, 0, wrong)
        with self.assertRaises(ValueError):
            loops.iteration_events(p, 4, policy)
        p['clusters'][2][1][2] += 256
        with self.assertRaises(ValueError):
            loops.iteration_events(p, 2, policy)

    def test_cost_projection_is_physical(self):
        estimate = import_module(pkg.__name__ + '.rv_panel_estimate')
        p = example(5)
        for anchor in (None, 4, 6, 8):
            p['n_pipeline'] = loops.schedule_iterations(p, versions=2, after_nt=anchor)
            trace = list(estimate.project(p, 1))
            self.assertEqual(len(trace), 8+5*19)
            self.assertEqual(sum(e['work'] for e in trace if e['role'] == 'Y'),
                             1024*1280*2)
            w = [e for e in trace if e['role'] == 'W']
            self.assertEqual([e['base'] for e in w], [(5+i)*256*2048*2 for i in range(5)])
            self.assertEqual(sum(e['engine'] == 'matrix' for e in trace[:w[1]['issue']]),
                             anchor or 8)
            self.assertEqual(sum(e['engine'] == 'store' for e in trace[:w[1]['issue']]),
                             1 if anchor else 2)

    def test_descriptor_epoch(self):
        events = [dict(epoch=i//2, issue=i, iteration=i % 2, template=i % 2) for i in range(6)]
        template = [dict(point=[0, 0], defines=[12, 33], uses=[33, 12]),
                    dict(point=[1, 1], defines=[18], uses=[12, 18])]
        es = loops.bind_descriptors(events, template)
        self.assertEqual(es[-1]['descriptors'], [[12, 3], [18, 3]])
        self.assertEqual(es[2]['descriptor_last'], [2, 3])
        for bad in (dict(point=[0, 1]), dict(defines=[33]), dict(defines=[36])):
            mutated = [dict(template[0], **bad), template[1]]
            with self.assertRaises(ValueError):
                loops.bind_descriptors(events, mutated)

    def test_accumulator_reuse_is_cluster_relative(self):
        p = example(5, rows=2)
        pol = loops.schedule_iterations(p, versions=2, after_nt=6)
        for r in range(4):
            last = {}
            q = loops.iteration_events(p, r, pol)
            for e in q:
                if e['kind'] != 'overwrite_nt':
                    continue
                index = (e['rect'][0]//128) % 8
                self.assertEqual(e['slot'], 'acc%d_0' % index)
                self.assertEqual(e['previous'], last.get(index))
                self.assertEqual(e['generation'], e['epoch']*5+e['iteration'])
                last[index] = e['issue']
