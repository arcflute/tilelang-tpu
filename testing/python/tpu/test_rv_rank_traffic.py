# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Observe transfer direction without changing production lowering."""
import unittest
from importlib import import_module

from test_rv_plan_verify import pkg

scale = import_module(pkg.__name__ + '.rv_stream_scaling')
diagnostics = import_module(pkg.__name__ + '.rv_stream_diagnostic')


class RankTraffic(unittest.TestCase):
    def record(self, ranks):
        layout = scale.scaling_domain(1024, 4096, 4096, ranks, 'strong')
        policy = dict(cores=ranks, distribution='linear', rotate=False, separate=False)
        slots = [dict(name=k, size=8192) for k in ('A0', 'B0')]
        return dict(rows=1024, cols=4096, width=4096, op='add', scaling=layout,
                    regions=dict(ownership=layout['domain'], policy=policy),
                    problem=dict(buffers=slots, bank_count=4, bank_size=8192,
                                 alignment=128, capacity=32768),
                    addresses=dict(A0=0, B0=8192), starts=layout['starts'])

    def test_source_alternates_and_drains(self):
        for ranks in (1, 2, 4):
            for mode in ('minimal', 'read_write', 'two_reads'):
                code = []
                result = diagnostics.rank_traffic(self.record(ranks), mode, code.append)
                count = 1 if mode == 'minimal' else 16 // ranks
                reads = 2 if mode == 'two_reads' else 1
                self.assertEqual(result['payload'], count * ranks * 64 * 4096 * 2)
                self.assertEqual(sum('dma_ld(' in s for s in code), count * reads)
                self.assertEqual(sum('sync_i(' in s for s in code), count)
                self.assertEqual([s.strip() for s in code if 'dma_st(' in s],
                                 [f'rvt_dma_st(34, {8 + i % reads});' for i in range(count)])

    def test_pre_emit_rejection(self):
        for fault in ('overlap', 'rank', 'width', 'policy', 'operation'):
            q = self.record(4)
            if fault == 'overlap':
                q['addresses']['B0'] = 128
            elif fault == 'rank':
                q['regions']['ownership']['tiles'][1][0] = 0
            elif fault == 'width':
                q['cols'] = 8192
            elif fault == 'policy':
                q['regions']['policy']['rotate'] = True
            else:
                q['op'] = 'mul'
            code = []
            with self.assertRaises(ValueError):
                diagnostics.rank_traffic(q, 'two_reads', code.append)
            self.assertFalse(code)
