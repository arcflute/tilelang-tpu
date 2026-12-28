# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""One issue index space for rolled and unrolled rectangular transfers."""
from copy import deepcopy
from importlib import import_module
import unittest

from test_rv_plan_verify import pkg
from test_rv_panel_iterations import example, loops, panel, waves

cost = import_module(pkg.__name__+'.rv_stream_panel_cost')
est = import_module(pkg.__name__+'.rv_panel_estimate')
scale = import_module(pkg.__name__+'.rv_stream_scaling')
zero = dict.fromkeys('launch setup issue startup stride unaligned turn matrix vector load store'.split(), 0)


class PhysicalEvents(unittest.TestCase):
    def test_rolled_control(self):
        for n, size in ((1, 2), (3, 4), (5, 2), (8, 4)):
            p = example(n, wave=size, merge=size, rows=2)
            for node in p['nodes']:
                node['slot'] = loops.slot(p, node, 0, 1)[0]
            p['addresses'] = {'out': 4096}
            q = dict(p, n_pipeline=loops.schedule_iterations(p, versions=1))
            for r in range(p['cores']):
                a = list(est.project(p, r))
                self.assertEqual(a, list(scale.waves(p, r)))
                for i, (x, y) in enumerate(zip(a, cost.accesses(q, r), strict=True)):
                    self.assertEqual(x['issue'], i)
                    for field in ('issue', 'rect', 'inputs', 'deps', 'consumers', 'previous',
                                  'part', 'generation', 'wait_before', 'logical', 'address',
                                  'last_reader', 'completion_boundary', 'release_boundary'):
                        self.assertEqual(x[field], y[field], field)
                    if x['engine'] == 'store':
                        self.assertEqual(len(x['deps']), size)
                        self.assertEqual(x['rect'][1]-x['rect'][0], 128*size)
                        self.assertEqual([a[k]['address'] for k in x['deps']],
                                         [4096+j*1024 for j in range(size)])
                        self.assertTrue(all(a[k]['consumers'] == [i] for k in x['deps']))
            for mode in ('combined', 'directional', 'private', 'fluid'):
                rates = dict(zero, wait=1, load=1, store=1)
                self.assertEqual(cost.timeline(p, rates, mode), cost.timeline(q, rates, mode))

    def test_no_double_drain(self):
        for size in (1, 2, 4):
            p = panel.panel_graph('gemm', (512, 384, 512), (64, 128, 128), 2, 2,
                                  cluster=(4, 1), keep='X', defer=True)
            waves.arrange(p, size, 0)
            if size > 1:
                p['output_leases'] = panel.output_leases(p, size, size)
            result = cost.timeline(p, dict(zero, wait=1, wrapper=7), 'private')
            self.assertEqual(result['rank'], [12//size]*2)
            self.assertEqual(result['cost'], 12//size+7)
            self.assertEqual(list(map(len, result['drains'])), [12//size]*2)
            self.assertEqual(sum(e['work'] for e in est.project(p, 0)
                                 if e['role'] == 'Y'), 256*384*2)
            counters = [dict(nt=48, store=12//size, writes=500,
                             bytes=sum(result['bytes'].values())//2)]*2
            rates = dict.fromkeys('fixed field issue switch launch byte nt vector'.split(), 0)
            self.assertEqual(est.envelope(p, counters, dict(rates, sync=1),
                                          drain=True)['cost'], 12//size)

    def test_corruption(self):
        for action in ('missing', 'subregion', 'drain', 'duplicate', 'order'):
            g = deepcopy(example(3))
            lease = g['output_leases']
            b = lease['bundles'][0]
            if action == 'missing':
                b['sources'].pop()
            elif action == 'subregion':
                lease['rotation'][b['sources'][1]] = 0
            elif action == 'drain':
                b['drain'] = False
            elif action == 'duplicate':
                lease['issues'].append(b['logical'][0])
            else:
                lease['issues'].reverse()
            with self.assertRaises(ValueError):
                list(cost.accesses(g, 0))
