# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""The resident set, wave, reduction tile and DMA rectangle are separate."""
from importlib import import_module
import unittest

from test_rv_panel_iterations import loops, panel, waves
from test_rv_plan_verify import pkg

typed = import_module(pkg.__name__ + '.rv_stream_panel_typed')
bindings = import_module(pkg.__name__ + '.rv_stream_binding')


class Granularity(unittest.TestCase):
    def test_opt_in(self):
        for width in (128, 256, 512):
            self.assertFalse(bindings.direct_geometry(512, width, 2048))
            self.assertTrue(bindings.direct_geometry(512, width, 2048, granularity=1))
        for h, k, version in ((513, 2048, 1), (512, 1024, 1), (512, 2048, True)):
            self.assertFalse(bindings.direct_geometry(h, 256, k, granularity=version))

    def test_waves(self):
        for count in (1, 2, 3, 4, 5, 8):
            for h, cluster, window, join in [(512, 1, 1, 1), (512, 2, 2, 2),
                                              (256, 4, 4, 2), (256, 4, 2, 1)]:
                shape = (cluster*h*4, count*256, 2048)
                g = panel.panel_graph('gemm', shape, (h, 128, 2048), 4, 2,
                                      cluster=(cluster, 1), keep='X', defer=True,
                                      direct=True, granularity=1)
                waves.arrange(g, window, 1)
                g['output_leases'] = panel.output_leases(g, join, join)
                pol = loops.schedule_iterations(g, versions=2, after_nt=cluster)
                for rank in range(4):
                    es = loops.iteration_events(g, rank, pol)
                    self.assertEqual(sum(bool(i['drain']) for i in es),
                                     2*count*cluster//join)
                    self.assertEqual(sum(i['kind'] == 'weight' for i in es), 2*count)

    def test_no_oversized_rectangle(self):
        g = panel.panel_graph('gemm', (4096, 1024, 2048), (512, 256, 2048), 4, 2,
                              cluster=(4, 1), keep='X', defer=True,
                              direct=True, granularity=1)
        with self.assertRaises(ValueError):
            panel.output_leases(g, 4, 4)

    def test_tail_precision(self):
        args = ((2048, 1536, 2048), (512, 256, 2048), 4, 4)
        for rows in (64, 128, 256):
            g, code = typed.lower_panels('bias_silu', 'slice', *args, granularity=1,
                                         epilogue_rows=rows)
            self.assertEqual(g['epilogue_rows'], rows)
            self.assertEqual(code.count('sigmoid_fp32('), 512//rows)
            self.assertEqual(sum('act' in line and 'RM_HALF_TO_EVEN' in line for line in code.splitlines()), 512//rows)
        for step in (16, 96, 0, 512, True):
            with self.assertRaises(ValueError):
                typed.lower_panels('bias_silu', 'slice', *args, granularity=1,
                                   epilogue_rows=step)

    def test_group_not_matrix(self):
        g, code = typed.lower_panels('w8a16', 'group', (1536, 2048, 2048),
                                     (512, 128, 2048), 4, 1, assembly='vector', granularity=1)
        self.assertEqual(g['quantum'], [128, 128])
        self.assertIn('bf16', code)
