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


class Transfer(unittest.TestCase):
    def lower(self, op, *, cache='dequant', stagger=False, merge=1):
        typed = import_module(pkg.__name__+'.rv_stream_panel_typed')
        graph, src = typed.lower_panels(
            op, 'testpanel', (1024, 1536, 2048), (128, 256, 2048), 4, 2,
            wave=4, ahead=0, merge=merge, stagger=stagger, defer=True,
            cache=cache, cluster=(4, 1), keep='X',
            assembly='vector' if op == 'w8a16' else None)
        search.verify_wave(graph)
        return graph, src

    def test_consumer_contract(self):
        reuse, a = self.lower('w8a16')
        plain, b = self.lower('w8a16', cache='reload')
        self.assertNotEqual(a, b)
        for g, n in ((reuse, 1), (plain, 4)):
            for kind in ('weight', 'scale', 'convert', 'dequant'):
                self.assertEqual(sum(e['kind'] == kind for e in g['nodes']), n)
        with self.assertRaises(ValueError):
            search.verify_wave(dict(plain, cache='dequant'))
        self.assertLess(search.features(reuse)['aggregate'], search.features(plain)['aggregate'])

    def test_staggered_tail(self):
        plain, a = self.lower('bias_silu')
        interleaved, b = self.lower('bias_silu', stagger=True)
        self.assertNotEqual(a, b)
        self.assertEqual(plain['nodes'], interleaved['nodes'])
        for g, other in ((plain, interleaved), (interleaved, plain)):
            with self.assertRaises(ValueError):
                search.verify_wave(dict(g, order=other['order']))
        with self.assertRaises(ValueError):
            self.lower('bias_silu', stagger=1)
        self.lower('bias_silu', stagger=True, merge=4)

    def test_proposals(self):
        for op in ('bias_silu', 'w8a16'):
            args = op, [1024, 1536, 2048], 4
            trial = search.propose(*args, [(128, 256, 2048)], native=False,
                                   beam=6, max_proposals=32)
            choices, rejected, limited = search.alternatives(*args, trial['shortlist'], budget=3)
            self.assertTrue(limited)
            self.assertEqual(len(choices) + len(rejected), 3)
            self.assertTrue(any(x['options'].get('stagger') for x in choices))
        trial = search.propose('gemm', [2048]*3, 4, [(128, 256, 1024)],
                               native=True, beam=1, max_proposals=2)
        self.assertEqual(len(trial['proposals']), 2)
        self.assertFalse(trial['shortlist'])


class Interference(unittest.TestCase):
    def test_drained_and_overlapping(self):
        for n in (1, 2, 3, 4, 5, 8):
            p = example(n, rows=2)
            for cut in (None, 4, 6, 8):
                p['n_pipeline'] = search.schedule_iterations(p, versions=2, after_nt=cut)
                events = list(search.accesses(p, 1))
                weights = [e for e in events if e['kind'] == 'weight']
                overlap = [(x['issue'], y['issue']) for x, y in itertools.combinations(weights, 2)
                           if not any(e['drain'] for e in
                                      events[max(x['consumers']):y['issue']])]
                self.assertEqual(binding.interference(events), overlap)
                for spec in binding.candidates(None, controls=True):
                    self.assertEqual(binding.colorable(events, spec),
                                     not overlap or all(v == 1 for v in spec.values()))

    def test_feature_tier(self):
        p = example(2)
        with self.assertRaises(ValueError):
            search.score(search.features(p), {'scalar_steps': 1})


class Singleton(unittest.TestCase):
    def test_elided_column(self):
        axes = import_module(pkg.__name__+'.rv_stream_nt')._panel_axes
        self.assertEqual(axes(512, 256, 128, 256, [(4, 'i')], True), ('i', 0))
        for m, n, fold in [(512, 512, True), (1024, 256, True), (512, 256, False)]:
            with self.assertRaises(ValueError):
                axes(m, n, 128, 256, [(4, 'i')], fold)


class DecodedFields(unittest.TestCase):
    def test_reference_and_rewrite(self):
        measure = import_module(pkg.__name__+'.rv_stream_resource_model').fields
        first = [['cfggr', 33, 32], ['cfggr_shape', 33, 3],
                 ['cfgtr', 8, 16], ['cfgtr_shape', 8, 3], ['dma_ld', 8, 33]]
        seq = first + [['sync_i', 1, 0]] + first
        p = measure(seq)
        self.assertEqual(p['history'][0]['references'], [4])
        self.assertEqual(p['history'][0]['waits_before_write'], 1)
        self.assertEqual(p['history'][0]['next_write'], 6)
        self.assertEqual(p['history'][2]['generation'], 2)
        self.assertEqual(p['changed']['cfgtr'], 1)
        for invalid in (first[1:], first[:3]+first[4:], first+first[1:2],
                        first+[['unknown']], first[:2]+[['cfgtr', 33, 4]]):
            with self.assertRaises(ValueError):
                measure(invalid)

    def test_domain_fallback(self):
        model = import_module(pkg.__name__+'.rv_stream_resource_model')
        fit = dict(weights={'n': 1.0}, domain={'n': [1, 3]}, intercept=0,
                   training_error_log=0.1)
        ok, rest = model.rerank(fit, [dict(score=i, n=n)
                                     for i, n in enumerate([4, 3, 2, None])], lambda x: x)
        self.assertEqual([p['n'] for _, p in ok], [2, 3])
        self.assertEqual([p['n'] for p in rest], [4, None])
