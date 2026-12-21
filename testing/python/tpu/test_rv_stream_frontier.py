# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Tiny exact references and shared-port sensitivity checks, CPU only."""
import itertools
import sys
import types
import unittest
from pathlib import Path

pkg = types.ModuleType('pure_frontier')
pkg.__path__ = [str(Path(__file__).resolve().parents[3]/'tilelang/engine')]
sys.modules[pkg.__name__] = pkg
from pure_frontier.rv_stream_fragments import graph
from pure_frontier.rv_stream_hierarchy import prepare
from pure_frontier.rv_stream_matrix import tile_graph
from pure_frontier.rv_stream_timeline import exact_orders, shared_trace


def sample(n=2, cores=2, mode='linear', **overrides):
    opts = dict(version=3, cores=cores, pattern='U0', distribution=mode,
                rotate=False, method='critical', separate=False, strict=False,
                layout='best', probe=False, compact=True)
    opts.update(overrides)
    return prepare(n*cores*64, 512, 512, opts)


class FrontierTest(unittest.TestCase):
    def test_independent_enumeration(self):
        for n,pattern in [(1,'U2A'),(2,'U0')]:
            h = sample(n,pattern=pattern)
            nodes,deps,_ = graph(h['local'],512,pattern,2)
            def legal(order):
                pos = {v:i for i,v in enumerate(order)}
                return all(pos[j]<pos[i] for i,row in enumerate(deps) for j in row)
            brute = [p for p in itertools.permutations(range(len(nodes))) if legal(p)]
            self.assertEqual(set(brute),set(exact_orders(deps)))
            self.assertTrue(legal([nodes.index(e) for e in h['events']]))
        nt = tile_graph('gemm',[0,64,0,128],1024,512)
        deps = [{v for v,_ in n['edges']} for n in nt]
        paths = list(exact_orders(deps))
        self.assertTrue(paths)
        self.assertTrue(all(p.index(2)<p.index(5) for p in paths))

    def test_contention(self):
        h = sample(4,4)
        costs = {m:shared_trace(h,512,m) for m in ('private','direction','shared','fluid')}
        self.assertGreater(costs['shared']['total'],costs['private']['total'])
        for m,baseline in costs.items():
            self.assertEqual(len(baseline['tails']),4)
            shift = shared_trace(h,512,m,offsets=[31]*4)
            self.assertEqual(shift['total']-baseline['total'],31)
            for k in (4,12):
                scaled = shared_trace(h,512,m,service=[9*k,6*k,11*k],issue=[2*k,k,k])
                self.assertEqual(scaled['total'],k*baseline['total'])
            self.assertEqual(len(set(v[0][0] for v in baseline['rows'])),4)

    def test_shards_and_bounds(self):
        self.assertEqual(sample(4,4,'group')['ownership']['tiles'][1],[2,3,10,11])
        self.assertEqual(sample(4,4,'linear')['ownership']['tiles'][1],[4,5,6,7])
        self.assertEqual(sample(4,buffers=[3,2,2])['local']['versions'],[3,2,2])
        for kw in [dict(cores=8),dict(exchange=99),dict(prefetch=3),dict(buffers=[1,1,4])]:
            with self.assertRaises(ValueError):
                sample(**kw)


if __name__ == '__main__':
    unittest.main()
