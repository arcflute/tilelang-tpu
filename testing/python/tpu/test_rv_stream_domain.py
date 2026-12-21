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

from pure_fragments import rv_stream_domain as domain


class Domain(unittest.TestCase):
    def test_count(self):
        for n in (1, 2, 4):
            p=plan.schedule(n,n,True,versions=[2]*3)
            h=domain.early_histogram(p)
            if n<4:
                self.assertEqual(h,domain.early_histogram(p,True))
            else:
                self.assertEqual(h,(42027601,43525093,19956569,4900944,555498))
        self.assertEqual(sum(h),110965705)

    def test_last_iteration(self):
        for n in (1,2,8):
            events=[[t,0,64] for t in range(n*4)]
            self.assertEqual(graph.opportunities(events),(0,0,0))
            early=sorted(events,key=lambda v:v[0]%4)
            self.assertEqual(graph.opportunities(early)[2],2*(n-1))
            domain.verify_counts(early,graph.opportunities(early))
            for wrong in [[False,0,2*(n-1)],[0,0,2*n],[1,0,2*(n-1)]]:
                with self.assertRaises(ValueError):
                    domain.verify_counts(early,wrong)
            with self.assertRaises(ValueError):
                domain.verify_counts(early[:-1],(0,0,0))

    def test_tails(self):
        for cores,total,dist in itertools.product((1,2,4), (0,1,3,8,31), ('linear','cyclic','group')):
            tiles=domain.distribute(total,cores,dist,2,True)
            self.assertEqual(sorted(sum(tiles,[])),list(range(total)))
            tiles[-1].append(0)
            with self.assertRaises(ValueError):
                domain.owners(tiles,total,cores)
        for w in (2048,4096,8192,16384):
            m=domain.tile_domain(2**22//w,w,w,4)
            self.assertEqual(m['work'],[2**20]*4)

if __name__=='__main__':
    unittest.main()
