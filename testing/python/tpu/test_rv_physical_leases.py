# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Single-generation synthetic tests independent of the compiler bootstrap."""
import importlib
import unittest

from test_rv_mixed import pkg

L = importlib.import_module(pkg.__name__+'.rv_physical_leases')


class Physical(unittest.TestCase):
    def test_only_one_register_retained(self):
        rows = []
        waits = []
        for i in range(2):
            keys = [[r,i+1] for r in ('GR32','TR17')]
            for key in keys:
                rows.append(dict(key=key,config=i*3,reader=i*3+1,
                                 allocation='synthetic_pool' if key[0]=='TR17' else 'fixed_emitter'))
            waits.append(dict(releases=keys,marker=i*3+2))
        ledger = dict(identity='fixture',generations=rows,synthetic_group_end=waits)
        for gen,stop in [(1,'live_rewrite'), (2,'live_exit')]:
            key = ['TR17',gen]
            weak = L.delayed(ledger,key,weak=True)
            self.assertEqual(weak['reason'],stop)
            self.assertEqual(weak['pending'],[key,['GR32',2]] if gen == 1 else [key])
            if gen == 1:
                self.assertEqual(weak['path'][-1],['define',3,['GR32',2]])
            self.assertEqual(L.delayed(ledger,key,weak=False)['at'],gen*3-1)
        for key in (['TR17',True],['GR32',1],['TR17',3]):
            with self.assertRaises(ValueError):
                L.delayed(ledger,key,weak=True)

    def test_scope_is_never_authority(self):
        base = dict(module='X',worker=0,object='F',lifetime=42,definition=['TR11',1])
        for label, value in dict(module='Y',worker=False,object='G',lifetime=43,
                                 definition=['GR11',1],implicit_alias=True,held=True,
                                 proven=True).items():
            self.assertEqual(L.scope_diagnostic(base,{**base,label:value}), 'INVALID')
        for trial in (base, {}, {**base,'initialization':'reuse'}):
            self.assertEqual(L.scope_diagnostic(base,trial),'UNKNOWN')
