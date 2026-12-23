# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Panel ownership, SSA and text generation, without a runtime."""
import importlib
import unittest

from test_rv_mixed import pkg

panels = importlib.import_module(pkg.__name__+'.rv_stream_panels')
typed = importlib.import_module(pkg.__name__+'.rv_stream_panel_typed')


class PanelTest(unittest.TestCase):
    def test_volume(self):
        for r in (1, 2, 4):
            for g in {1, r}:
                for a in (1, 2, 4):
                    p = panels.panel_graph('gemm', (2048,)*3, (128, 128, 1024), r, g,
                                           cluster=(a, 1), keep='X')
                    ts = [panels.traffic(p, i) for i in range(r)]
                    out = sum(sum(v['logical_bytes'].values()) for v in ts)
                    self.assertEqual(out, (8*(r//g)+128//a+8)*2**20)
                    self.assertEqual(sum(t['operations']['accumulate_nt'] for t in ts), 256)

    def test_domains(self):
        for shape in [(1024, 1536, 2048), (2048, 1024, 1024)]:
            for op in ('gemm', 'bias_silu', 'w8a16', 'bias'):
                cfg = dict(cluster=(2, 1), order='column', keep='W')
                p = panels.panel_graph(op, shape, (64, 128, 128), 4, 2, **cfg)
                stores = set()
                for r in range(4):
                    ev = list(panels.expand(p, r))
                    for idx, e in enumerate(ev):
                        self.assertTrue(all(0 <= j < idx for j in e['deps']))
                        if e['kind'] == 'write':
                            box = tuple(e['rect'])
                            self.assertNotIn(box, stores)
                            stores.add(box)
                self.assertEqual(len(stores)*64*128, shape[0]*shape[1])
                if op != 'gemm':
                    _, pl = typed.lower_panels(op, 'unitnt', shape, (64, 128, 128), 4, 2, **cfg)
                    self.assertEqual('sigmoid_fp32' in pl, op == 'bias_silu')
                    self.assertEqual(pl.count('dma::store('), 2)

    def test_half_group(self):
        p = panels.panel_graph('w8a16', (128, 256, 256), (64, 128, 64), 1, 1, cluster=(2, 1))
        events = list(panels.expand(p, 0))
        scales = [e for e in events if e['role'] == 'scale']
        self.assertEqual([s['rect'] for s in scales],
                         [[i, i+1, k, k+1] for i in (0, 1) for k in (0, 1)])
        self.assertEqual(sum(e['kind'] == 'dequant' for e in events), 8)
        self.assertEqual(sum(e['engine'] == 'matrix' for e in events), 16)
        for shape in ((128, 256, 96), (130, 256, 128), (128, 257, 128)):
            with self.assertRaises(ValueError):
                panels.panel_graph('w8a16', shape, (64, 128, 64), 1, 1)

    def test_single_k(self):
        p = panels.panel_graph('gemm', (128, 128, 64), (64, 128, 64), 1, 1, cluster=(2, 1))
        counts = panels.traffic(p, 0)['operations']
        self.assertNotIn('accumulate_nt', counts)
        self.assertEqual(counts['overwrite_nt'], 2)
        self.assertEqual(counts['weight'], 1)

    def test_rank_grid_does_not_change_global_loop_domain(self):
        from unittest.mock import patch

        nt = importlib.import_module(pkg.__name__ + '.rv_stream_panel_nt')
        image = 'unit-test allocation identity'
        plan = panels.panel_graph('gemm', (512, 512, 128), (64, 128, 128), 4, 2,
                                  cluster=(4, 1), keep='X')
        plan['assigned'] = nt.digest(image)
        pin = nt.digest(plan)
        with patch.object(nt, '_source', return_value=None):
            child, _ = nt.repartition_assigned(plan, image, 1, 'example', expected_plan=pin)
            self.assertEqual(child['rank_grid'], [1, 4])
            self.assertEqual(child['nodes'], plan['nodes'])
            def boxes(p):
                return sorted(tuple(rect) for shard in p['owners'] for rect in shard)
            self.assertEqual(boxes(child), boxes(plan))
            self.assertNotEqual(plan['owners'], child['owners'])
            for bad, grid in ((image, True), (image, 4), ('changed', 1)):
                with self.assertRaises(ValueError):
                    nt.repartition_assigned(plan, bad, grid, 'example', expected_plan=pin)
            plan['nodes'][0]['outer'] = False
            with self.assertRaises(ValueError):
                nt.repartition_assigned(plan, image, 1, 'example', expected_plan=nt.digest(plan))
