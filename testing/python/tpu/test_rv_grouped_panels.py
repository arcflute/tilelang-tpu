# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""CPU-only adversarial checks on region and drain contracts."""
from copy import deepcopy
from importlib import import_module
import unittest

from test_rv_plan_verify import pkg

graph = import_module(pkg.__name__ + ".rv_stream_panels")
check = import_module(pkg.__name__ + ".rv_stream_panel_check")
typed = import_module(pkg.__name__ + ".rv_stream_panel_typed")


class Grouping(unittest.TestCase):
    def test_assembly(self):
        for r in (1, 2, 4):
            for k in (256, 512, 1024, 2048):
                for mode in ('strips', 'vector'):
                    for w in (128, 256):
                        g, source = typed.lower_panels(
                            'w8a16', 'example', (1024, 1536, 2048), (128, w, k),
                            r, r, cluster=(2, 1), keep='X', assembly=mode)
                        self.assertEqual(check.verify_panels(g)['tiles'], 8*1536//w)
                        self.assertIn('tiu::fmm2(', source)
                        for kind in ('scale', 'dequant', 'overwrite_nt'):
                            bad = deepcopy(g)
                            node = next(t for t in bad['nodes'] if t['kind'] == kind)
                            node['rect'][0] += 1
                            with self.assertRaises(ValueError):
                                check.verify_panels(bad)
                        if mode == 'strips':
                            join = next(t for t in g['nodes'] if t['kind'] == 'assemble')
                            join['args'][-1] = join['args'][0]
                            with self.assertRaises(ValueError):
                                check.verify_panels(g)

    def test_store_consumers(self):
        for n in (2, 4):
            for step in (1, n):
                g = graph.panel_graph('gemm', (2048,)*3, (128,256,2048),
                                      4, 2, cluster=(8,1), keep='X', defer=True)
                g['output_leases'] = graph.output_leases(g, n, step)
                self.assertEqual(check.verify_output_lease(g), 8//step)
                for key in ('drain', 'height', 'pitch', 'origin', 'sources'):
                    bad = deepcopy(g)
                    u = bad['output_leases']['bundles'][0]
                    u[key] = [1, 1] if key in ('origin','sources') else False
                    with self.assertRaises((ValueError, KeyError)):
                        check.verify_output_lease(bad)
                g['output_leases']['issues'].pop()
                with self.assertRaises(ValueError):
                    check.verify_output_lease(g)

    def test_legacy(self):
        with self.assertRaises(ValueError):
            graph.panel_graph('w8a16', (2048,)*3, (128,128,256), 1, 1)
        with self.assertRaises(ValueError):
            graph.panel_graph('w8a16', (2048,)*3, (128,128,64), 1, 1, assembly='vector')

    def test_controlled_residency(self):
        for op in ('w8a16', 'bias_silu'):
            opts = dict(keep='X', order='row', pipeline=True, defer=True,
                        assembly='vector' if op == 'w8a16' else None)
            points = typed.row_scaling_family(op, (2048,)*3, (128,256,2048), (4,1), **opts)
            self.assertEqual(len(points), 5)
            self.assertEqual(points[2]['series'], ['strong','weak'])
            for q in points:
                opt = q['options']
                g, src = typed.lower_panels(name='example', **opt)
                check.verify_panels(g)
                self.assertIn('ppl::enable_pipeline()', src)
                if 'weak' in q['series']:
                    self.assertEqual(opt['shape'][0], 512*opt['ranks'])
                self.assertEqual(len(g['clusters']), opt['ranks'])
                self.assertEqual([len(t) for t in g['clusters']],
                                 [opt['shape'][0]//(512*opt['ranks'])*8]*opt['ranks'])
            for shape in ((2176,2048,2048),(2048,1920,2048),(2048,2048,2047)):
                with self.assertRaises(ValueError):
                    typed.row_scaling_family(op, shape, (128,256,2048), (4,1), **opts)
            with self.assertRaises(ValueError):
                typed.row_scaling_family(op, (2048,)*3, (128,256,2048), (8,1), **opts)
