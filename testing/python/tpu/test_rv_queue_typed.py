# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Opt-in typed probes and rank-specific event sequences."""
from importlib import import_module
from itertools import product
import unittest
from test_rv_plan_verify import pkg

typed = import_module(pkg.__name__ + '.rv_stream_queue_typed')
native = import_module(pkg.__name__ + '.rv_stream_queue_probe')


class QueueProbes(unittest.TestCase):
    def test_stagger(self):
        for mode in ['dma', 'matrix', 'both']:
            a = native.partition(mode, 4, 4)
            b = native.partition(mode, 4, 4, stagger=True)
            self.assertEqual(dict(a, stagger=True), b)
            native.validate(b)
            self.assertNotIn('stagger', a)
            self.assertNotEqual(b['events'][0]['gr'], b['events'][1]['gr'])

    def test_stagger_guard(self):
        for bad in [1, 'yes', None]:
            with self.assertRaises(ValueError):
                native.partition('both', 4, 4, stagger=bad)
        with self.assertRaises(ValueError):
            native.partition('matrix', 4, 1, stagger=True)
        b = native.partition('dma', 4, 4, stagger=True)
        b['events'][0]['gr'] = b['events'][1]['gr']
        with self.assertRaises(ValueError):
            native.validate(b)

    def test_typed_axes(self):
        for mode, role in product(['H', 'A', 'B', 'AB', 'BA', 'serial'], ['load', 'matrix']):
            s, source = typed.prepare('panel', mode, partner=role)
            self.assertFalse(s['execution_allowed'])
            self.assertEqual(source.count('dma::store'), len(s['outputs']))
            self.assertEqual(s['elements'][-1], 256*sum(n for _, n in s['outputs']))
            self.assertEqual(source.count('tpu_poll'), 2+(mode == 'serial'))
            self.assertEqual('tiu::fmul' in source, mode not in ('A', 'H'))
            if role == 'matrix' and mode in ('AB', 'BA'):
                self.assertEqual(source.index('tiu::fmul') < source.index('tiu::fmm2'), mode == 'BA')

    def test_mixed(self):
        for ranks, tasks in [(1, 4), (2, 4), (4, 4), (2, 8), (4, 16)]:
            s, source = typed.prepare('chain', 'AB', partner='chain', tasks=tasks, ranks=ranks)
            self.assertEqual(s['elements'], [tasks*256*2048]*2+[tasks*32, tasks*256*256])
            self.assertIn('turn<'+str(tasks//ranks), source)
            self.assertIn('row/128', source)
            self.assertLess(source.index('tiu::fmul'), source.index('tiu::fmm2'))

    def test_contract(self):
        for invalid in [dict(ranks=True), dict(tasks=3), dict(ranks=4, tasks=2),
                        dict(shift=True), dict(partner='weight')]:
            with self.assertRaises(ValueError):
                typed.prepare('probe', 'AB', **invalid)
        with self.assertRaises(ValueError):
            typed.prepare('bad name', 'AB')
