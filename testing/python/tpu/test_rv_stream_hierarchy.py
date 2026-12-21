# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""No SDK. Time is relative to the input tick, without a hardware interpretation."""
import sys
import types
import unittest
from pathlib import Path

pkg = types.ModuleType('pure_hierarchy')
pkg.__path__ = [str(Path(__file__).resolve().parents[3]/'tilelang/engine')]
sys.modules[pkg.__name__] = pkg
from pure_hierarchy.rv_stream_fragments import graph, opportunities
from pure_hierarchy.rv_stream_hierarchy import prepare, views
from pure_hierarchy.rv_stream_timeline import timeline


def proposal(**options):
    p = dict(version=2,strict=False,pattern='U2A',cores=1,method='critical',
             distribution='linear',rotate=False,separate=True,layout='best',probe=False)
    return prepare(256,16384,16384,dict(p,**options))


class Hierarchy(unittest.TestCase):
    def test_scale(self):
        h = proposal()
        nodes,deps,_ = graph(h['local'],16384,'U2A',2)
        order = [nodes.index(e) for e in h['events']]
        for shared in (True,False):
            total,spans = timeline(nodes,deps,order,16384,shared)
            for scale in (4,12):
                t,w = timeline(nodes,deps,order,16384,shared,scale)
                self.assertEqual(t,total*scale)
                self.assertEqual(w,[tuple(i*scale for i in s) for s in spans])
        self.assertEqual(sum(e[2] for e in nodes if e[0] % 4==0),4*16384)

    def test_masks(self):
        orders = set()
        for mask in range(16):
            h = proposal(method='mask',mask=mask)
            self.assertEqual(opportunities(h['events'])[0],mask.bit_count())
            orders.add(str(h['events']))
        self.assertEqual(len(orders),16)
        for i in (6,12,24,48):
            outcome = proposal(method='beam',beam=i)['search']
            self.assertLessEqual(outcome['cost'],outcome['incumbent'])
            self.assertEqual(outcome['status'],'BOUNDED')

    def test_storage(self):
        h = proposal()
        self.assertEqual(views(h,2,8192,16384),[('A0R',0,8192),('B0',8192,16384),('C0',8192,16384)])
        for k in (dict(cores=True),dict(version=1),dict(pattern='U0'),
                  dict(method='mask',mask=16),dict(strict=True)):
            with self.assertRaises(ValueError):
                proposal(**k)

    def test_domains(self):
        for n in (1,2,4):
            h = proposal(cores=n,distribution='cyclic',rotate=True)
            self.assertEqual(sorted(sum(h['ownership']['tiles'],[])),list(range(4)))
            self.assertEqual(len(h['waves'][0]),24)


if __name__=='__main__':
    unittest.main()
