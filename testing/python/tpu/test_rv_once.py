# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""No SDK, worker launch, or shared authority."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import rv_once as gate


def sample():
    bindings = {k:gate.fingerprint(k.encode()) for k in
                ('module','runner','source','input','dependencies','target','environment')}
    return dict(id='stub-0001',domain='offline-stub-v1',admit=True,calls=1,
                binding=bindings,start=40,until=60,
                limit=dict(seconds=5,cpu=1,bytes=4096,file=1024,workers=1))


class OneClaim(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.request = sample()
        self.pin = gate.enroll_stub(self.root,self.request)

    def take(self):
        return gate.claim(self.root,self.request,self.pin,self.request['binding'],44)

    def test_duplicate_after_missing_log(self):
        slot = self.take()
        gate.finish(slot,'uncertain')
        (slot/'result').unlink()
        with self.assertRaises(OSError):
            self.take()

    def test_torn_debit(self):
        slot = gate._slot(self.root,self.request['id'])
        (slot/'claim').write_bytes(b'')
        with self.assertRaises(FileExistsError):
            self.take()

    def test_substitution(self):
        for key in self.request['binding']:
            d = dict(self.request['binding'])
            d[key] = '9'*64
            with self.assertRaises(gate.Declined):
                gate.claim(self.root,self.request,self.pin,d,44)
        self.take()

    def test_no_real_domain(self):
        for k,v in [('domain','real'),('admit',1),('calls',True),('until',44),('start',45)]:
            req = dict(self.request)
            req[k] = v
            with self.assertRaises(gate.Declined):
                gate.validate(req,gate.fingerprint(gate.wire(req)),req['binding'],44)

    def test_readback(self):
        frames = [b'a12b', b'c34d', b'ewwf']
        refs = dict(RNE=b'56', RTZ=b'57', RUP=b'58', RDN=b'59')
        log = dict(token='fresh',ok=True,clean=True,copies=[x.hex() for x in frames])
        log['return'] = 0
        log['copies'][2] = b'e56f'.hex()
        res = gate.verify_readback(log,'fresh',frames,refs,1)
        self.assertEqual(res,dict(RNE=[], RTZ=[0], RUP=[0], RDN=[0]))
        for i,v in [(0,b'a02b'),(1,b'c34e'),(2,b'ewwf'),(2,b'e56')]:
            bad = deepcopy(log)
            bad['copies'][i] = v.hex()
            with self.assertRaises(gate.Declined):
                gate.verify_readback(bad,'fresh',frames,refs,1)

    def test_parent_reference_integrity(self):
        sent = [b'a12b', b'c34d', b'ewwf']
        refs = dict(RNE=b'56', RTZ=b'57', RUP=b'58', RDN=b'59')
        for token, frames, values in [
            ('', sent, refs), ('ok', sent, {}), ('ok', sent, dict(refs, RNE=b'5')),
            ('ok', [sent[0], sent[0], sent[2]], refs), ('ok', sent, dict(refs, RDN=b'ww'))
        ]:
            reply = dict(token=token, ok=True, clean=True, copies=[x.hex() for x in frames])
            reply['return'] = 0
            reply['copies'][2] = b'e56f'.hex()
            with self.assertRaises(gate.Declined):
                gate.verify_readback(reply, token, frames, values, 1)
