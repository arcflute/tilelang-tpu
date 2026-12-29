# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Metamorphic tests for cut selection and placement feedback."""
import random
import unittest
from importlib import import_module
from test_rv_plan_verify import pkg

window = import_module(pkg.__name__ + '.rv_stream_queue_panels')
q = import_module(pkg.__name__ + '.rv_stream_queue')


def cases():
    tasks = q.position_window(8, 10, 60)['events']
    for k in range(1, 9):
        order = list(range(8))
        order.insert(k, 8)
        yield dict(cut=k), [q._project(dict(enumerate(tasks)), order)]


class PrefixTests(unittest.TestCase):
    def test_same_set(self):
        p = dict(schema=1, rates=dict(launch=0, issue=1), depth=dict(load=2))
        pool = list(cases())
        def solve(pool):
            return window.choose_window(pool, [p], beam=8)
        base = solve(pool)
        self.assertEqual(len(base['orders']), 8)
        self.assertGreater(len(base['decision_log']), 0)
        self.assertEqual(base['orders'][0]['costs'][0], 80)
        self.assertEqual(base, solve(reversed(pool)))
        for i in range(32):
            random.Random(i).shuffle(pool)
            self.assertEqual(solve(pool), base)

    def test_decision_changes(self):
        p = dict(schema=1, rates=dict(launch=0, issue=1), depth=dict(load=2))
        r = dict(p, fractions={'matrix+load': .2, 'load+matrix': .2})
        orders = [window.choose_window(cases(), [v], beam=2) for v in [p, r]]
        self.assertNotEqual(*(d['orders'][0]['options'] for d in orders))
        self.assertTrue(all(d['reason'] == 'BOUNDED' for d in orders))

    def test_feedback(self):
        p = dict(schema=1, rates=dict(launch=0, issue=1), depth=dict(load=2))
        pool = list(cases())
        pre = window.choose_window(pool, [p])
        def allocate(x):
            if x == pre['orders'][0]['options']:
                raise ValueError('capacity')
            return pool[x['cut']-1][1], {'projection': 'trial'}
        z = window.rebind(pre, [p], allocate, attempts=4)
        self.assertEqual((z['attempts'], len(z['rejected']), len(z['replay'])), (4, 1, 3))
        self.assertEqual(z['search']['orders'][0]['options'], pre['orders'][1]['options'])

    def test_reject_domain(self):
        with self.assertRaises(ValueError):
            window.choose_window([], [], limit=0)
        p = dict(schema=1, rates=dict(launch=0, issue=1))
        self.assertFalse(window.choose_window([], [p])['orders'])
        with self.assertRaises(ValueError):
            window.choose_window([({}, [dict(events=[], execution_allowed=True)])], [p])
