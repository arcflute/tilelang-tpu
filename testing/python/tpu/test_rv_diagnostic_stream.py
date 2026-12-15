# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Ordered diagnostic bytes at the one-way launch boundary. No service calls."""
from hashlib import sha256
import unittest

from rv_diagnostic_stream import Stream, profile, replay


def sample(base=0x713000000010):
    return tuple([b'entry '+str(i).encode() for i in range(10)] +
                 [b'base 0x%x zone 0x%x' % (base, base+2**30),
                  b'mapping 0x%x' % (base+2**30), b'initialized'])


class DiagnosticStream(unittest.TestCase):
    token = b'c'*48
    boundary = b'@ready ' + token + b'\n'
    lines = sample()
    data = b'\n'.join(lines) + b'\n'

    def new(self):
        return Stream(profile(self.lines), self.token)

    def test_relocated_zone_split_writes(self):
        raw = b'\n'.join(sample(0x716000000010)) + b'\n' + self.boundary
        s = self.new()
        for byte in raw:
            s.feed(bytes([byte]))
        s.release()
        self.assertFalse(s.finish(eof=True, io_ok=True, truncated=False)['faults'])

    def test_same_number_of_lines(self):
        for change in (self.data.replace(b'7130', b'7120', 1),
                       self.data.replace(b'entry 8', b'entry 7'),
                       self.data.replace(b'entry 8', b'unknown'),
                       b'\n'.join(self.lines[::-1])+b'\n'):
            s = self.new()
            s.feed(change+self.boundary)
            with self.assertRaises(ValueError):
                s.release()

    def test_partial_and_repeated_frames(self):
        for raw in (b'', self.data[8:], self.data[:-1], self.data*2, b'x'*65537):
            s = self.new()
            s.feed(raw+self.boundary)
            with self.assertRaises(ValueError):
                s.release()

    def test_permanent_veto(self):
        s = self.new()
        s.feed(self.data+b'fa')
        s.feed(b'iled\n'+self.boundary)
        with self.assertRaises(ValueError):
            s.release()
        s.feed(self.data+self.boundary)
        with self.assertRaises(ValueError):
            s.release()

    def test_failure_after_grant(self):
        s = self.new()
        s.feed(self.data+self.boundary)
        s.release()
        s.feed(b'unknown\n')
        self.assertEqual(s.faults[0], (14, 'unexpected line', True))
        with self.assertRaises(ValueError):
            s.release()

    def test_independent_ingress(self):
        raw = self.data+self.boundary
        receipt = dict(count=len(raw), digest=sha256(raw).hexdigest(), diagnostics=13,
                       truncated=False, io_ok=True, eof=True)
        replay(profile(self.lines), self.token, raw, receipt)
        for change in (dict(eof=1), dict(eof=False), dict(io_ok=False), dict(truncated=True),
                       dict(count=len(raw)-1), dict(digest=''), dict(diagnostics=12)):
            with self.assertRaises(ValueError):
                replay(profile(self.lines), self.token, raw, dict(receipt, **change))

    def test_no_error_profile(self):
        with self.assertRaises(ValueError):
            profile(self.lines[:-1] + (b'initialization failed',))
