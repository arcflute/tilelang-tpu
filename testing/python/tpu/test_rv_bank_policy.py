# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Check the additional bank boundary independently of emitter names."""
import unittest

from rv_panel_iteration_decode import layout


class Placement(unittest.TestCase):
    def test_bank_policy(self):
        shape, tile = (512, 512, 512), (64, 128, 512)
        slots = dict(W1=2048, X0=1024, X3=1024, acc0_0=512, acc1_0=512,
                     out=512, W1_v1=2048)
        sizes = [dict(name=k, size=v) for k, v in slots.items()]
        p = dict(buffer_count=len(slots), buffers=sizes, alignment=64,
                 bank_size=4096, bank_count=3, capacity=12288)
        addr = dict(W1=0, X0=2048, X3=3072, acc0_0=4096, acc1_0=4608,
                    out=5120, W1_v1=5632)
        padded = dict(addr, W1_v1=8192)
        args = (shape, tile, (2, 1), 2, 2)
        self.assertEqual(layout(p, addr, *args)[-1], 7680)
        self.assertEqual(layout(p, padded, *args, weight_layout='separate_bank')[-1], 10240)
        for table, option in ((padded, 'compact'), (addr, 'separate_bank'),
                              (dict(addr, W1_v1=4096), 'compact'), (padded, 'unknown')):
            with self.assertRaises(ValueError):
                layout(p, table, *args, weight_layout=option)
        with self.assertRaises(ValueError):
            layout(dict(p, bank_count=2, capacity=8192), padded, *args,
                   weight_layout='separate_bank')
