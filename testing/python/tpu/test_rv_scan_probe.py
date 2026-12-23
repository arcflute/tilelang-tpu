# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
import unittest

import rv_scan_probe as p


class PairBasis(unittest.TestCase):
    def test_guards_and_bindings(self):
        tx = p.inputs()
        answer = p.output(tx)
        rx = tx[:7]+[answer]
        p.verify(tx, rx, answer)
        for i in range(8):
            for offset in (0, 128, 256, -129, -1):
                bad = list(rx)
                b = bytearray(bad[i])
                b[offset] ^= 1
                bad[i] = bytes(b)
                with self.assertRaises(ValueError):
                    p.verify(tx,bad,answer)
        with self.assertRaises(ValueError):
            p.identify(answer[256:8448], 16, 1)

    def test_multisets(self):
        for t in range(2):
            for k, count in ((16, 3876), (32, 10), (64, 1)):
                found = 0
                for pair, m, data in p.enumerate_signatures(p.inputs(), k, t):
                    found += 1
                    if pair == (0,0,8,8):
                        self.assertEqual(m, [[2,0,0,0],[0]*4,[2,0,0,0],[0]*4])
                    if found == 1:
                        data[-1] ^= 1
                        with self.assertRaises(ValueError):
                            p.identify(data, k, t)
                self.assertEqual(found, count)
