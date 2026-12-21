# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Check grouped scale locations and typed reduction order without a runtime."""
import unittest
import sys
import types
from pathlib import Path

pkg = types.ModuleType('matrix_study')
pkg.__path__ = [str(Path(__file__).resolve().parents[3]/'tilelang/engine')]
sys.modules[pkg.__name__] = pkg
from matrix_study.rv_stream_matrix import tile_graph, partition, schedule_tile


class Matrix(unittest.TestCase):
    def test_ragged(self):
        for m,n in ((1,5),(129,257),(63,1),(223,189)):
            for c in (1,2,4):
                for ng in (1,c):
                    boxes = partition(m,n,64,128,c,ng,'rotate')
                    coverage = bytearray(m*n)
                    for row in boxes:
                        for a,b,x,y in row:
                            for i in range(a,b):
                                for j in range(x,y):
                                    coverage[i*n+j]+=1
                    self.assertEqual(coverage,bytearray([1])*(m*n))

    def test_scale_group(self):
        for cache in (False,True):
            nodes=tile_graph('w8a16',[64,127,127,258],263,64,cache=cache)
            keys=[v['range'] for v in nodes if v['kind']=='scale']
            self.assertEqual(keys,[[0,3,i,i+1] for i in ([0,1,2] if cache else [0,0,1,1,2])])
            events=schedule_tile(nodes)
            start={i:b for i,b,_ in events}
            end={i:e for i,_,e in events}
            for v in nodes:
                for j,_ in v['edges']:
                    self.assertLessEqual(end[j],start[v['i']])

    def test_accumulator(self):
        for op in ('gemm','bias_silu','w8a16'):
            nodes=tile_graph(op,[0,64,0,128],2048,128)
            kinds=[n['kind'] for n in nodes]
            self.assertEqual(kinds.count('overwrite_nt'),1)
            self.assertEqual(kinds.count('accumulate_nt'),15)
            self.assertTrue(all(n['dtype']=='fp32' for n in nodes if n['engine']=='matrix'))
            if op=='bias_silu':
                self.assertEqual(kinds[-6:],['bias','broadcast_bias','add','silu','round','write'])
                self.assertEqual(kinds.count('add'),1)
            self.assertLessEqual(max(x[2] for x in schedule_tile(nodes)),
                                 max(x[2] for x in schedule_tile(nodes,serial=True)))


    def test_modulo(self):
        from matrix_study.rv_stream_matrix import reductions
        for k in (64,128,256,512,1024):
            pairs = reductions([0,64,0,128],2048,k)
            for graph,route in pairs:
                self.assertEqual(sorted(route['order']),list(range(len(graph))))
                seen=set()
                for i in route['order']:
                    self.assertTrue({u for u,_ in graph[i]['edges']} <= seen)
                    seen.add(i)
                self.assertEqual(len(route['prologue']),len(route['drain']))
                self.assertEqual(len(route['drain']),route['distance'])
                self.assertGreaterEqual(route['ii_bound'],route['resource_bound'])
            self.assertLessEqual(pairs[0][1]['cost'],reductions([0,64,0,128],2048,k,True)[0][1]['cost'])
            pipelined=[v for _,v in pairs if v['distance']>0]
            self.assertTrue(pipelined)
            self.assertLessEqual(pairs[0][1]['cost'],min(v['cost'] for v in pipelined))
            self.assertTrue(all(v['prologue'] and v['steady'] and v['drain'] for v in pipelined))

    def test_modulo_reject(self):
        from matrix_study.rv_stream_matrix import reduction_pipeline
        graph=tile_graph('gemm',[0,64,0,128],2048,128,versions=1)
        for versions,distance in ((1,1),(2,1),(2,2),(0,0)):
            with self.assertRaises(ValueError):
                reduction_pipeline(graph,16,versions,distance)


if __name__=='__main__':
    unittest.main()
