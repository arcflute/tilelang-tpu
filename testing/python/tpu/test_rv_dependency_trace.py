# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
import importlib
import unittest

from test_rv_mixed import pkg

D = importlib.import_module(pkg.__name__+'.rv_dependency_trace')


class Dependency(unittest.TestCase):
    def test_half_open_lane(self):
        self.assertEqual([D.mask(a,64) for a in (0,8128,8129,8192,16320,16384,262080)],
                         [1,1,3,2,2,4,1<<31])
        self.assertNotEqual(D.mask(8128,64),D.mask(8128,256))
        for a,size in [(False,64),(0,0),(-1,64),(262081,64)]:
            with self.assertRaises(ValueError):
                D.mask(a,size)

    def test_window(self):
        self.assertEqual(D.recover_target(0,2**20-1),2**20)
        self.assertEqual(D.recover_target(0,0),0)
        self.assertEqual(D.recover_target(0,2**19),0)
        self.assertIsNone(D.recover_target(2**19,0))
        self.assertIsNone(D.recover_target(0,2**32-1))
        with self.assertRaises(ValueError):
            D.recover_target(True,1)

    def test_pair(self):
        a = dict(object='F',worker=1,epoch=2,accepted=True,mode='current',
                 snapshot_generation=3,dma=4,arithmetic=6)
        b = dict(a,dma=5)
        self.assertEqual(D.sample_pair(a,b,3),'RELATIVE_ONLY')
        for t in (5,6):
            self.assertEqual(D.sample_pair(a,b,t),'UNKNOWN')
        for k,v in dict(mode='history',object='F2',worker=0,snapshot_generation=4,epoch=None).items():
            self.assertEqual(D.sample_pair(a,{**b,k:v},7),'UNKNOWN')
        self.assertEqual(D.sample_pair(dict(a,accepted=False),b,7),'UNKNOWN')
        self.assertEqual(D.sample_pair(dict(a,dma=2**32-1),b,7),'UNKNOWN')
        self.assertEqual(D.sample_pair(a,a,7),'INVALID')
