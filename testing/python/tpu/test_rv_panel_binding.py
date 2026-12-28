# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Bounded generation, resource pressure and value identity controls."""
import itertools
import unittest
from importlib import import_module
from test_rv_plan_verify import pkg
from test_rv_panel_iterations import example

search = import_module(pkg.__name__+'.rv_stream_resource_search')
binding = import_module(pkg.__name__+'.rv_stream_binding')


class Binding(unittest.TestCase):
    def test_color(self):
        for cut in (None, 1, 2, 4):
            for limits in itertools.product((1, 2), repeat=3):
                got = list(binding.candidates(cut, limits))
                expected = set()
                for pattern in itertools.product((0, 1), repeat=3):
                    if any(x >= n for x, n in zip(pattern, limits)):
                        continue
                    values = [tuple(i*p % 2 for p in pattern) for i in range(5)]
                    if cut and any(any(x == y for x, y in zip(a, b))
                                   for a, b in zip(values, values[1:])):
                        continue
                    expected.add(pattern)
                self.assertEqual(expected, set(tuple(s.values()) for s in got))

    def test_reject(self):
        for spec in binding.candidates(None, controls=True):
            pipe = dict(versions=1+int(spec['local'] == 1), after_nt=None)
            binding.validate(spec, pipe)
            if set(spec.values()) != {1}:
                with self.assertRaises(ValueError):
                    binding.validate(spec, dict(pipe, after_nt=1))
            with self.assertRaises(ValueError):
                binding.validate(dict(spec, tr=True), pipe)
        with self.assertRaises(ValueError):
            search.panel_graph('w8a16', (2048,)*3, (128, 512, 2048), 4, 2, direct=True)

    def test_generations(self):
        for n in (1, 2, 3, 4, 5, 8):
            graph = example(n, rows=2)
            sets = [search.reuse_regions(graph, r) for r in range(4)]
            self.assertEqual(len(set().union(*sets)), sum(map(len, sets)))
            self.assertEqual(search.features(graph)['max_rank']['reloads'], n)
            with self.assertRaises(ValueError):
                search.reuse_regions(dict(graph, noalias=False), 0)

    def test_shape_fallback(self):
        for ranks in (1, 2, 4):
            args = ('gemm', (1024, 1536, 2048), ranks, [(128, 256, 2048)])
            def proposals(cap):
                return search.propose(*args, native=True, beam=6, max_proposals=24,
                                      budget=cap, available=(1, 2, 2))['shortlist']
            self.assertEqual(proposals(8), [])
            ok = proposals(110*1024)
            self.assertTrue(ok)
            self.assertTrue(all(r['options']['binding']['local'] == 0 for r in ok))
