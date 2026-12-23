# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Offline checks for wave boundaries and rectangular panel stores."""
from copy import deepcopy
from importlib import import_module
import unittest

from test_rv_plan_verify import pkg

graph = import_module(pkg.__name__ + ".rv_stream_panels")
check = import_module(pkg.__name__ + ".rv_stream_panel_check")
typed = import_module(pkg.__name__ + ".rv_stream_panel_typed")
waves = import_module(pkg.__name__ + ".rv_stream_waves")


class Waves(unittest.TestCase):
    def test_families(self):
        for op in ('w8a16', 'bias', 'bias_silu', 'gemm'):
            for width in (1024, 2048):
                for size in (1, 2, 3, 4):
                    for ahead in (0, 1, 4):
                        args = dict(cluster=(4, 1), keep='X', defer=True)
                        if op == 'w8a16':
                            args['assembly'] = 'vector'
                        g = graph.panel_graph(op, (1024, 1536, 2048), (128, 256, width),
                                              4, 2, **args)
                        before = deepcopy(g['nodes'])
                        waves.arrange(g, size, ahead)
                        self.assertEqual(check.verify_wave(g), 4)
                        self.assertEqual(before, g['nodes'])
                        self.assertEqual(len(set(g['order'])), len(before))
                        self.assertEqual(sum(len(o) for o in g['owners']), 48)

    def test_prefetch_scope(self):
        g = graph.panel_graph('gemm', (1024, 1536, 2048), (128, 256, 2048),
                              1, 1, cluster=(4, 1))
        for size, look in ((0, 0), (1, -1), (True, 0), (1, 5), (8, 1)):
            with self.assertRaises(ValueError):
                waves.arrange(g, size, look)
        waves.arrange(g, 1, 1)
        self.assertEqual(check.verify_wave(g), 4)
        for k, v in [('size', 2), ('ahead', 0), ('invariants', 1)]:
            b = deepcopy(g)
            b['waves'][k] = v
            with self.assertRaises(ValueError):
                check.verify_wave(b)

    def test_combined_stores(self):
        for op in ('bias_silu', 'bias', 'w8a16'):
            args = {'assembly': 'vector'} if op == 'w8a16' else {}
            g, text = typed.lower_panels(op, 'probe', (1024, 1536, 2048), (128, 256, 2048),
                                        4, 2, cluster=(4, 1), wave=2, merge=2, **args)
            self.assertEqual(check.verify_wave(g), 4)
            self.assertEqual(check.verify_output_lease(g), 2)
            self.assertEqual(text.count('dma::store(g_y.sub_view(joined,'), 2)
            for field in ('pitch', 'height', 'drain'):
                b = deepcopy(g)
                b['output_leases']['bundles'][0][field] = 0
                with self.assertRaises(ValueError):
                    check.verify_wave(b)
            b = deepcopy(g)
            b['output_leases']['issues'][-2:] = b['output_leases']['issues'][-2:][::-1]
            with self.assertRaises(ValueError):
                check.verify_wave(b)
            b = deepcopy(g)
            b['output_leases']['rotation'][b['output_leases']['bundles'][0]['sources'][1]] = 0
            with self.assertRaises(ValueError):
                check.verify_wave(b)
        with self.assertRaises(ValueError):
            typed.lower_panels('bias', 'probe', (1024, 1536, 2048), (128, 256, 2048),
                               1, 1, cluster=(2, 2), merge=2, wave=2)
