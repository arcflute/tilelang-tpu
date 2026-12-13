# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Unit cases under explicit synthetic publication assumptions only."""
from copy import deepcopy
import importlib
import unittest

from test_rv_mixed import pkg
from test_rv_staged import O, sample

E = importlib.import_module(pkg.__name__+'.rv_execution_edges')
I = importlib.import_module(pkg.__name__+'.rv_execution_check')


def pair():
    c = sample()
    c.update(profile='P0', descriptor_pool=dict(version='synthetic-load-tr-v1',
        registers=[11], reserved=[], occupied=[], excluded=[]),
        groups=[[0],[1],[3,2],[4]], prefixes=[[0],[0,1],[0,1,3,2],[0,1,3,2,4]])
    other = dict(name='X',kind='load',reads=['GX'],dest='L3',
                 fields={'TR11':['11'],'GR32':['32']})
    for k in ('source','issued'):
        c[k].insert(3,deepcopy(other))
    return c


class Execution(unittest.TestCase):
    def test_decode_and_prefix(self):
        normal = dict(comparable=True,delivered=True,enabled=True,normal=True,closed=True)
        def evaluate(value,ref=12,bound=39,**kw):
            return E.relation(value,ref,bound,{40:3},**{**normal,**kw})
        for x in (34,38,39):
            self.assertEqual(evaluate(x),('covered',x,None))
        self.assertEqual(evaluate(40),('additional',40,3))
        self.assertEqual(evaluate(40,implied=(3,)),('transitive',40,3))
        for k in ('comparable','closed','delivered'):
            self.assertEqual(evaluate(40,**{k:False})[0],'UNKNOWN')
        for x,ref,expect in [(0,2**20,2**20),(0,2**19,0),(2**19-1,0,2**19-1)]:
            self.assertEqual(evaluate(x,ref)[1],expect)
        for x,ref in [(2**19,0),(0,2**32-1)]:
            self.assertEqual(evaluate(x,ref)[0],'outside_window')
        self.assertEqual(evaluate(40,None)[0],'UNKNOWN')
        self.assertEqual(evaluate(40,None,enabled=False)[0],'disabled')
        self.assertEqual(evaluate(40,normal=False)[0],'control_or_exception')
        self.assertEqual(evaluate(40,delivered=1)[0],'INVALID')
        self.assertEqual(evaluate(1<<20,comparable=False)[0],'INVALID')
        self.assertEqual(evaluate(41)[0],'UNKNOWN')

    def test_history_and_floor(self):
        # Last arithmetic write constrains DMA, which tags its write with
        # the pre-increment count. A store read also enters the table.
        seeds = {(0,2,'W'):9, (1,0,'W'):38}
        steps = [(1,0,4,39),(0,5,4,12),(1,4,0,40),(0,0,4,13)]
        self.assertEqual(list(E.history_steps(steps,seeds,[0,0])),[9,39,12,40])
        self.assertEqual(list(E.history_steps(steps,seeds,[41,14])),[14,41,14,41])
        changed = [(1,0,16,39),*steps[1:]]
        self.assertEqual(list(E.history_steps(changed,seeds,[0,0])),[0,38,12,40])
        self.assertEqual(list(E.history_steps([(0,4,0,5)],{(1,2,'W'):2**20+8},[7,0])),[8])

    def test_read_and_publish_are_distinct(self):
        c = pair()
        edges = [[3,2]]
        baseline = O.explore(c)
        self.assertEqual(baseline['completion_orders'],2)
        for gate in ('read','publish'):
            v = O.gated(c,edges,gate)
            self.assertEqual(v['status'],O.VALID)
            self.assertEqual(v['completion_orders'],1)
            oracle = I.reference(c,edges,gate,v['witnesses'])
            self.assertEqual({k:v[k] for k in oracle},oracle)
            x = {r['action'][0]:r['blocked'] for r in v['witnesses']}
            if gate=='read':
                self.assertEqual(x,{'read0':True,'read1':True})
            else:
                self.assertEqual(x,{'read0':False,'read1':False,'write':False,'publish':True})
            v['witnesses'][0]['prefix'].pop()
            with self.assertRaises(ValueError):
                I.reference(c,edges,gate,v['witnesses'])

    def test_closed_cycle_and_budget(self):
        c = pair()
        # A deliberately impossible pair of full commands, no external producer.
        r = O.gated(c,[[3,2],[2,3]],'read')
        self.assertTrue(r['deadlock'] and r['prefix'])
        self.assertEqual(r['terminals'],0)
        self.assertEqual(O.gated(c,[[3,2]],'read',max_states=9)['status'],'BOUNDED')
        for bad in ([[0,2]],[[3,3]],[[False,2]],None,[[3,2],[3,2]]):
            self.assertEqual(O.gated(c,bad,'read')['status'],'INVALID')
