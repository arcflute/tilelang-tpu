# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""CPU-only tests for fragment ready sets and placement hypotheses."""
import itertools
import sys
import types
import unittest
from pathlib import Path

pkg = types.ModuleType('pure_fragments')
pkg.__path__ = [str(Path(__file__).resolve().parents[3]/'tilelang/engine')]
sys.modules[pkg.__name__] = pkg
from pure_fragments import rv_stream_plan as plan
from pure_fragments import rv_stream_fragments as graph
from pure_fragments import rv_stream_windows as windows


class Frontier(unittest.TestCase):
    def setUp(self):
        self.plan = plan.schedule(4, 4, True, 'WCAB', [2,2,2], 2)
        self.base = {r+str(j): (2*i+j)*1024 for i,r in enumerate('ABC') for j in range(2)}
        self.problem = dict(bank_size=512, bank_count=16, capacity=8192, alignment=64,
                            buffers=[dict(name=k,size=1024) for k in self.base])
        self.rates = [13,4,14,1,2]

    def test_independent_six(self):
        nodes, deps, _ = graph.graph(self.plan,512,'U1',2)
        orders = set(graph.prefixes(deps[:6]))
        arcs = [(0,1),(2,3),(4,5),(0,4),(2,4),(1,5),(3,5)]
        brute = {p for p in itertools.permutations(range(6))
                 if all(p.index(a)<p.index(b) for a,b in arcs)}
        self.assertEqual(orders,brute)
        self.assertEqual((len(orders),sum(all(p.index(i)+1==p.index(i+1)
                                             for i in (0,2,4)) for p in orders),
                          sum(p.index(4)<p.index(3) for p in orders)), (16,2,7))
        _,budget = graph.beam(self.plan,nodes[:6],deps[:6],self.problem,self.base,
                              512,self.rates,'early',96)
        self.assertEqual(budget['pruned'],0)

    def test_whole_producer_and_reuse(self):
        nodes, deps, edges = graph.graph(self.plan,512,'U2B',2)
        left, right = nodes.index([2,0,256]), nodes.index([2,256,256])
        self.assertTrue({0,1} <= deps[left] and {0,2} <= deps[right])
        self.assertTrue({left,right} <= deps[nodes.index([3,0,512])])
        self.assertTrue({left,right} <= deps[nodes.index([8,0,512])])
        self.assertTrue({'WAW','RAW','WAR'} <= {v[2] for v in edges})
        for seq in (nodes[:-1],nodes+[nodes[-1]],nodes[1:]+nodes[:1],
                    nodes[:3]+[nodes[5]]+nodes[3:5]+nodes[6:]):
            with self.assertRaises(ValueError):
                graph.replay(self.plan,512,'U2B',2,seq)

    def test_shapes(self):
        for split in graph.SPLITS:
            for n in (2,4):
                nodes,_,_ = graph.graph(self.plan,512,split,n)
                doc = graph.replay(self.plan,512,split,n,nodes)
                self.assertLessEqual(doc['peak'],6144)

    def test_alternation(self):
        opts = dict(order='refine',placement='window',pieces=2,rates=self.rates,limit=8)
        for kind,objective,index in [('U1','early',0),('U2B','early',0),('stream','write',1)]:
            reg, _, report = graph.propose(self.plan,512,self.problem,self.base,
                                           dict(opts,pattern=kind,objective=objective))
            self.assertGreater(reg['opportunities'][index],0)
            self.assertEqual(report['layout_count'],720)
            self.assertEqual(report['refined']['status'],'BOUNDED')

    def test_time(self):
        def weight(a,b):
            return windows.pressure([(a,('A0',0,64),False,False),
                                     (b,('B0',0,64),True,True)])
        self.assertEqual(weight((0,2),(2,4)),{})
        self.assertEqual(weight((3,8),(4,9)),weight((10,15),(11,16)))
        self.assertEqual(sum(weight((2,5),(4,6)).values()),6)
        term=weight((1,3),(1,3))
        swap=dict(self.base,A0=self.base['B0'],B0=self.base['A0'])
        costs=list(windows.costs(self.problem,term,[self.base,swap]))
        self.assertEqual(costs[0],costs[1])



class Training(unittest.TestCase):
    def test_regression(self):
        from pure_fragments.rv_stream_proposals import fit, predict, evaluate
        model = fit([[2,4],[1,4],[3,4]],[2,1,3])
        self.assertGreater(predict(model,[3,4]),predict(model,[1,4]))
        self.assertEqual(evaluate([2,1,3],[2,1,3])['regret'],0)
        self.assertEqual(evaluate([2,1,3],[2,3,1])['spearman'],-1)
        self.assertIsNone(evaluate([1,1],[1,2])['spearman'])
        with self.assertRaises(ValueError):
            fit([[1],[2,3]],[2,3])


if __name__=='__main__':
    unittest.main()
