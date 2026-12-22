# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent coverage and stale-value tests for rank-local panel reuse."""
import importlib
import itertools
import unittest

from test_rv_mixed import pkg

verify = importlib.import_module(pkg.__name__+'.rv_stream_panel_check').verify_panels
make = importlib.import_module(pkg.__name__+'.rv_stream_panels').panel_graph


class TestPanelConsumer(unittest.TestCase):
    def test_non_square(self):
        for op, ranks, order in itertools.product(('gemm', 'w8a16', 'bias_silu', 'bias'),
                                                 (1, 2, 4), ('row', 'column', 'snake')):
            graph = make(op, [512, 1024, 256], [64, 128, 64], ranks, min(2, ranks),
                         cluster=[2, 2], order=order)
            data = verify(graph)
            self.assertEqual(data['tiles'], 64)
            self.assertEqual(data['loads']['X'], 128)
            if op == 'w8a16':
                self.assertEqual(data['loads']['scale'], 64)
                self.assertEqual(data['operations']['dequant'], 128)

    def test_all_topological_orders(self):
        graph = make('gemm', (64, 128, 128), (64, 128, 128), 1, 1)
        hits = []
        for order in itertools.permutations(graph['order']):
            graph['order'] = order
            try:
                verify(graph)
                hits.append(order)
            except ValueError:
                pass
        self.assertEqual(hits, [(0, 1, 2, 3, 4), (1, 0, 2, 3, 4)])

    def test_damage(self):
        for op, role, key, val in (
                ('w8a16', 'scale', 'rect', [0, 1, 1, 2]),
                ('w8a16', 'scale_view', 'dtype', 'fp16'),
                ('gemm', 'W', 'outer', True),
                ('gemm', 'acc', 'kind', 'accumulate_nt'),
                ('gemm', 'acc', 'users', []),
                ('gemm', 'acc', 'rect', [0, 64, 0, 128, 64, 128]),
                ('bias_silu', 'bias', 'rect', [128, 256]),
                ('bias_silu', 'post', 'dtype', 'fp16'),
                ('bias_silu', 'activation32', 'engine', 'view')):
            g = make(op, [256, 1024, 256], [64, 128, 64], 2, 1, cluster=[2, 2], keep='X')
            next(node for node in g['nodes'] if node['role'] == role)[key] = val
            with self.assertRaises(ValueError):
                verify(g)

    def test_rank_overlap(self):
        graph = make('gemm', [256, 256, 128], [128, 128, 128], 2, 1)
        graph['owners'][1] = graph['owners'][0]
        graph['clusters'][1] = graph['clusters'][0]
        with self.assertRaises(ValueError):
            verify(graph)
