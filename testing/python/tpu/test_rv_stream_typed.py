# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Four-role validation without importing a vendor runtime."""
import sys
import types
import unittest
from pathlib import Path

pkg=types.ModuleType('typed_study')
pkg.__path__=[str(Path(__file__).resolve().parents[3]/'tilelang/engine')]
sys.modules[pkg.__name__]=pkg
from typed_study.rv_stream_typed import program, packet, operands, verify_frames


class Typed(unittest.TestCase):
    def test_frames(self):
        for op in ('bias_silu','w8a16'):
            shape=(67,133,323)
            fields=operands(op,*shape)
            bases=[2**20*(i+1) for i in range(4)]
            abi=packet(op,shape,bases)
            self.assertEqual(len(abi),32)
            bodies=[bytes([i+1])*v['size'] for i,v in enumerate(fields)]
            rows=[bytes([37+j])*128+b+bytes([241-j])*128 for j,b in enumerate(bodies)]
            def check(x):
                verify_frames(op,shape,bases,abi,bodies[:3],bodies[3],x)
            check(rows)
            for i in range(4):
                for pos in (0,128,len(rows[i])-1):
                    bad=list(rows)
                    b=bytearray(rows[i])
                    b[pos]^=1
                    bad[i]=bytes(b)
                    with self.assertRaises(ValueError):
                        check(bad)
            for addr in (bases[:3],bases[:3]+[bases[0]],bases[:3]+[2**48-128]):
                with self.assertRaises(ValueError):
                    packet(op,shape,addr)

    def test_graph(self):
        for op in ('bias_silu','w8a16'):
            for n in (1,2,4):
                for k in (64,128):
                    doc,text=program(op,'typedtest',n,[64,128,k])
                    self.assertEqual(text.count('tiu::fmm2'),2048//k)
                    self.assertEqual(text.count('g_scale.sub_view'),16 if op=='w8a16' else 0)
                    self.assertEqual(text.count('sigmoid_fp32'),int(op=='bias_silu'))
                    self.assertEqual(len(doc['owners']),n)
                    self.assertIs(doc['execution_allowed'],False)
                    self.assertEqual(text.count('dma::store('),1)
                    self.assertIn('ppl::enable_pipeline()',text)

if __name__=='__main__':
    unittest.main()
