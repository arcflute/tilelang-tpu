# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Pure synthetic checks. No device, real receipt or compiler dependencies."""
from copy import deepcopy
import struct
import unittest

from rv_binary_check import reference, readback, windows
from rv_dispatch_manifest import select


class TestMembership(unittest.TestCase):
    def setUp(self):
        self.prior = dict(member='prior', closed=True, prior='a' * 64, debit='b' * 64,
                          receipt='c' * 64)
        self.one = dict(variant_id='current', sha256='d' * 64, limit=1)

    def choose(self, rows, prior, expected):
        return select(rows, ('current',), 'current', self.one['sha256'], prior, expected)

    def test_singleton(self):
        self.assertEqual(self.choose([self.one], self.prior, deepcopy(self.prior)), self.one)
        for rows in ([], [self.one] * 2, [dict(self.one, limit=True)],
                     [dict(self.one, sha256='a' * 64)], [dict(self.one, variant_id='old')]):
            with self.assertRaises(ValueError):
                self.choose(rows, self.prior, self.prior)
        self.assertEqual(self.choose([self.one], self.prior, self.prior), self.one)

    def test_bad_prior(self):
        for value in (None, {}, dict(self.prior, prior=None), dict(self.prior, closed=1),
                      dict(self.prior, closed=False), dict(self.prior, receipt='')):
            with self.assertRaises(ValueError):
                self.choose([self.one], value, value)
        with self.assertRaises(ValueError):
            self.choose([self.one], dict(self.prior, debit='9' * 64), self.prior)

    def test_manifest_order(self):
        keys = ('s', 'p', 'g')
        rows = [dict(variant_id=k, limit=1, sha256=str(n) * 64) for n, k in enumerate(keys)]
        for k, row in zip(keys, rows):
            self.assertEqual(select(rows, keys, k, row['sha256'], self.prior, self.prior), row)
            for bad in (rows[::-1], [*rows, row], [rows[0], rows[0], rows[2]]):
                with self.assertRaises(ValueError):
                    select(bad, keys, k, row['sha256'], self.prior, self.prior)


class TestBinary(unittest.TestCase):
    @staticmethod
    def frames():
        a = struct.pack('<640e', *(1 + i / 1024 for i in range(640)))
        b = struct.pack('<640e', *(-.25 + i / 4096 for i in range(640)))
        before = [b'X' * 128 + x + b'Z' * 128 for x in [a, b, b'\0\x7e' * 640]]
        after = [*before[:2], b'X' * 128 + reference('sub', a, b)['RNE'] + b'Z' * 128]
        return a, b, before, after

    def test_geometry(self):
        for rows, width, tile in [(4, 160, 32), (64, 4096, 512)]:
            bases = (128, 1 << 20, (1 << 48) - rows * width * 2 - 256)
            packet = struct.pack('<3Q', *(b+128 for b in bases))
            spans = windows(bases, packet, rows, width, tile)
            self.assertEqual(len(spans), 3 * rows * width // tile)
            for k, r, j, lo, hi in spans:
                self.assertEqual(lo, bases['ABC'.index(k)] + 128 + 2 * (r * width + j * tile))
                self.assertEqual(hi - lo, tile * 2)

    def test_extent(self):
        for bases in [(128, 512, 4096), (128, 2048, 1 << 48), (True, 2048, 8192)]:
            packet = struct.pack('<3Q', *(b+128 for b in bases))
            with self.assertRaises(ValueError):
                windows(bases, packet, 4, 160, 32)
        with self.assertRaises(ValueError):
            windows([128, 2048, 4096], bytes(24), 4, 160, 32)

    def test_round(self):
        x = struct.pack('<2e', 1, -1)
        y = struct.pack('<2e', 2**-11, -2**-11)
        z = reference('add', x, y)
        self.assertEqual(z['RNE'], x)
        self.assertEqual(z['RTZ'], x)
        self.assertEqual(z['RUP'], struct.pack('<HH', 0x3c01, 0xbc00))
        self.assertEqual(z['RDN'], struct.pack('<HH', 0x3c00, 0xbc01))

    def test_order_and_operator(self):
        a, b, sent, rx = self.frames()
        readback('sub', sent, rx, a, b)
        for payload in (reference('sub', b, a)['RNE'], reference('add', a, b)['RNE'],
                        reference('mul', a, b)['RNE'], sent[2][128:-128],
                        rx[2][192:-128] + rx[2][128:192]):
            wrong = rx[2][:128] + payload + rx[2][-128:]
            with self.assertRaises(ValueError):
                readback('sub', sent, [*rx[:2], wrong], a, b)

    def test_full_readback(self):
        a, b, sent, rx = self.frames()
        for inputs, frames in [(sent[:2], rx[:2]), (sent, rx[::-1]),
                               (sent, [*rx[:2], rx[2][:-2]])]:
            with self.assertRaises(ValueError):
                readback('sub', inputs, frames, a, b)
        for index in range(3):
            for pos in (0, 128, 1535):
                frames = list(rx)
                damaged = bytearray(frames[index])
                damaged[pos] ^= 1
                frames[index] = bytes(damaged)
                with self.assertRaises(ValueError):
                    readback('sub', sent, frames, a, b)
