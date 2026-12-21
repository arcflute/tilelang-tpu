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
from typed_study.rv_stream_typed import program, packet, operands, verify_frames, serialize_typed_calls


class Typed(unittest.TestCase):
    def test_grid_policy(self):
        for op, step in [('w8a16',64), ('bias_silu',512)]:
            opts = dict(groups=2, enable=True, pipeline=False)
            whole, text = program(op, 'columnwork', 4, [64,128,step], traversal='column', **opts)
            self.assertTrue(whole['scheduled'])
            self.assertNotIn('ppl::enable_pipeline', text)
            self.assertLess(text.index('int v=0'), text.index('int u=0'))
            self.assertEqual(whole['owners'][3][1], [1088,1152,1024,1152])
            snake, _ = program(op, 'snakecase', 4, [64,128,step], traversal='snake', **opts)
            self.assertEqual(snake['owners'][0][8], [64,128,896,1024])
            self.assertEqual([sorted(a) for a in whole['owners']],
                             [sorted(a) for a in snake['owners']])
            for way in ['snake','row','column']:
                d,_ = program(op,'calibrate',4,[64,128,step],panel=2,traversal=way,**opts)
                for r,boxes in enumerate(d['owners']):
                    self.assertEqual([(a,c) for a,b,c,e in boxes],
                                     [(r//2*1024,r%2*1024+x) for x in (0,128)])
            for config in [dict(panel=True),dict(panel=0),dict(panel=8),dict(traversal='invalid'),
                           dict(groups=3),dict(pipeline=1),dict(groups=False)]:
                with self.assertRaises(ValueError):
                    program(op,'rejected',4,[64,128,step],**config)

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

    def test_lowered_strict_control(self):
        args = ('bias_silu', 'singlepass', 1, [64, 128, 1024])
        doc, _ = program(*args, enable=False)
        sample = ('void singlepass_inner(void){\n'
                  '    rvt_dma_ld(a, b);\n'
                  '    rvt_fmm2_nt(x);\n    rvt_fmm2a_nt(x);\n'
                  '    rvt_fmm2_nt(x);\n    rvt_fmm2a_nt(x);\n'
                  '    rvt_dma_st(c, d);\n}\n'
                  'int singlepass_entry(const void * args) {\n'
                  '    singlepass_inner();\n    rvt_sync_i(0xdeadbeef, 0);\n}\n')
        serial, names = serialize_typed_calls(doc, sample)
        body = serial.split('int singlepass_entry')[0]
        self.assertEqual(names[-1], 'dma_st')
        self.assertEqual(body.count('rvt_sync_i('), len(names))
        self.assertEqual(serial.replace('    rvt_sync_i(0xdeadbeef, 0);\n', '', len(names)), sample)
        for invalid in [serial, sample.replace('rvt_dma_ld', 'rvt_unknown'),
                        sample.replace('rvt_dma_st', 'rvt_parallel'),
                        sample.replace('rvt_fmm2_nt', 'rvt_fmm2a_nt')]:
            with self.assertRaises(ValueError):
                serialize_typed_calls(doc, invalid)
        with self.assertRaises(ValueError):
            serialize_typed_calls(program(*args)[0], sample)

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
