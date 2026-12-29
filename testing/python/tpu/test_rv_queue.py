# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent tick oracle and opt-in queue tests."""
from importlib import import_module
from itertools import product
from copy import deepcopy
import random
import unittest
from test_rv_plan_verify import pkg

q = import_module(pkg.__name__ + '.rv_stream_queue')
b = import_module(pkg.__name__ + '.rv_stream_queue_probe')
engine = import_module(pkg.__name__ + '.rv_stream_engine')


def ticks(k, depth, blocked=False, half=False):
    """Two serial ports. Integer half-cycles of service, one upload per tick."""
    seq = ['D']*k+['M']+['D']*(8-k)
    outstanding = completed = at = 0
    dma = nt = None
    admitted = start = None
    for now in range(300):
        if dma == 0:
            completed += 1
            outstanding -= 1
            dma = None
        if at < len(seq):
            if seq[at] == 'M':
                admitted = now
                at += 1
            elif outstanding < depth:
                outstanding += 1
                at += 1
        if outstanding and dma is None:
            dma = 20
        if admitted is not None and nt is None and (not blocked or completed >= k):
            nt = 120
            start = now
        if completed == 8 and nt == 0:
            return admitted, start, now
        delta = 1 if half and nt and dma else 2
        if nt:
            nt -= delta
        if dma:
            dma -= delta
    raise AssertionError('unreachable')


def profile(n=2, **changes):
    return dict(schema=1, rates=dict(launch=0, issue=1), depth={'load': n}, **changes)


def graph(k, blocked=False):
    events = []
    for i in range(9):
        m = i == k
        events.append(dict(index=i, kind='matrix' if m else 'load',
                           duration=60 if m else 10,
                           edges=[('RAW', j) for j in range(i)] if m and blocked else []))
    return dict(events=events, execution_allowed=False)


class Behavior(unittest.TestCase):
    def test_fixture(self):
        for k, n, block, half in product(range(9), (1, 2, 3, 4, 6, 8, 16), (0, 1), (0, 1)):
            p = profile(n, fractions={'matrix+load': .5, 'load+matrix': .5} if half else {})
            t = q.replay([graph(k, block)], p)
            row = t['windows'][0][k]
            self.assertEqual((row['accept'], row['start'], t['cost']), ticks(k, n, block, half))
        self.assertEqual(ticks(5, 2), (31, 31, 91))
        self.assertEqual(ticks(5, 2, True), (31, 50, 110))
        self.assertEqual(ticks(5, 2, False, True)[2], 140)

    def test_service(self):
        g = graph(8)
        g['events'].pop()
        for n in (1, 2, 4, 8):
            self.assertEqual(q.replay([g], profile(n))['cost'], 80)
        self.assertEqual(q.replay([g], profile(8, slots={'load': 8},
                                                interval={'load': 2}))['cost'], 24)
        for credit, expected in [('start', 1), ('finish', 10), ('publish', 12)]:
            sim = q.replay([g], profile(1, credit=credit, delay={'load': 2}))
            self.assertEqual(sim['windows'][0][1]['accept'], expected)

    def test_bypass(self):
        p = profile(8)
        g = graph(1, True)
        self.assertEqual(q.replay([g], p)['windows'][0][2]['start'], 10)
        g['events'][0]['duration'] = 4
        p.update(delay={'load': 20})
        self.assertEqual(q.replay([g], p)['windows'][0][2]['start'], 4)
        self.assertEqual(q.replay([g], dict(p, ordered_head=True))['windows'][0][2]['start'], 24)

    def test_no_reservation(self):
        g, h = graph(1, True), graph(0)
        h['events'] = h['events'][:1]
        sim = q.replay([g, h], profile(shared=['matrix']))
        self.assertEqual(sim['windows'][1][0]['start'], 0)
        self.assertEqual(sim['windows'][0][1]['start'], 60)

    def test_hard_edges(self):
        g = graph(2)
        g['events'][2]['kind'] = 'wait'
        g['events'][2]['duration'] = 0
        g['events'][0]['release'] = 2
        out = q.replay([g], profile(8))['windows'][0]
        self.assertEqual(out[0]['release'], 20)
        self.assertEqual(out[3]['accept'], 20)
        self.assertEqual(out[2]['outstanding'], 2)
        g['events'][2]['edges'] = [('RAW', 3)]
        with self.assertRaises(ValueError):
            q.replay([g], profile())

    def test_limits(self):
        self.assertEqual(q.replay([], profile())['cost'], 0)
        with self.assertRaises(ValueError):
            q.replay([graph(4)], profile(), budget=3)
        with self.assertRaises(ValueError):
            q.replay([graph(4)], profile(False))
        with self.assertRaises(ValueError):
            q.replay([dict(graph(4), backend_waits_unknown=True)], profile())

    def test_calibration(self):
        rec = [dict(unit='example', split='train', graphs=[graph(i)], time=7+2*ticks(i, 2)[2])
               for i in range(1, 9)]
        fit = q.fit(rec, [profile(i) for i in (1, 2, 4, 8)])
        self.assertEqual(fit['scores'][0]['loss'], 0)
        self.assertEqual(fit['scores'][0]['scale'], 2)
        with self.assertRaises(ValueError):
            q.fit(rec+[rec[0]], [profile()])
        rec[0]['split'] = 'holdout'
        with self.assertRaises(ValueError):
            q.fit(rec, [profile()])

    def test_order(self):
        g = q.position_window(8, 10, 60)
        for speed, k in ((1, 3), (.2, 8)):
            p = profile(2, fractions={'matrix+load': speed, 'load+matrix': speed})
            result = q.schedule(g, [p], beam=12)
            self.assertEqual(result['orders'][0].index(8), k)
            self.assertEqual(result['reason'], 'exhaustive')
            self.assertEqual(len(result['orders']), 8)
            for seed in range(32):
                random.Random(seed).shuffle(g['events'])
                self.assertEqual(q.schedule(g, [p], beam=12), result)
        self.assertEqual(q.schedule(g, [profile()], beam=1)['reason'], 'BOUNDED')
        g['events'] = [dict(index=0, kind='load', edges=[('order', 1)]), dict(index=1, kind='load', edges=[('order', 0)])]
        self.assertFalse(q.schedule(g, [profile()])['orders'])

    def test_position(self):
        for kind in ('load', 'store', 'matrix'):
            signatures = []
            for k in range(1, 9):
                spec = b.position(kind, k, 1024)
                b.validate(spec)
                signatures.append(sorted((e['slot'], e['tr']) for e in spec['events'] if 'slot' in e))
            self.assertEqual(signatures[1:], signatures[:-1])

    def test_probe(self):
        for n in (1, 2, 4):
            for kind in ('matrix', 'dma', 'both'):
                b.validate(b.partition(kind, 4, n))
        for nt in (1, 2, 4, 8):
            b.validate(b.chains(128, nt, 32, 1))
            b.validate(b.reuse(nt, True, False))
        for mode in ('H', 'A', 'B', 'serial', 'AB', 'BA'):
            b.validate(b.pair('matrix', 'vector', mode))
        with self.assertRaises(ValueError):
            b.Burst(3)
        with self.assertRaises(ValueError):
            b.pair('matrix', 'dequantize', 'AB')

    def test_reject(self):
        a = b.chains(128, 1, 32, 1)
        for key, value in (('tr', 27), ('deps', [0, 1, 2]), ('k', 1024)):
            bad = deepcopy(a)
            bad['events'][4][key] = value
            with self.assertRaises((KeyError, ValueError)):
                b.validate(bad)
        p = b.Burst(1)
        p.load('x', (256, 2048))
        with self.assertRaises(ValueError):
            p.load('y', (256, 2048), tr=8)

    def test_generic(self):
        a = profile(2, assume_program_order=True)
        a['rates'].update(setup=1, vector=1, store=1, matrix=1, load=1, wait=1)
        for op in ('gemm', 'bias_silu', 'w8a16'):
            t = engine.explore(op, [2048]*3, 4, [(128, 256, 2048)], [],
                               profiles=[a], beam=2, max_proposals=4)
            self.assertEqual(len(t['selected']), 2)
