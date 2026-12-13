# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
from copy import deepcopy
import importlib
import unittest

from test_rv_mixed import pkg

S = importlib.import_module(pkg.__name__+'.rv_issue_samples')
A = importlib.import_module(pkg.__name__+'.rv_execution_check')
L = importlib.import_module(pkg.__name__+'.rv_execution_layout')


class Decision(unittest.TestCase):
    def test_verified_before_use(self):
        b = dict(plan_digest='p', shadow=dict(actual_addresses=[0], rebound_plan={}))
        cc = dict(selected='baseline', trials=[], study=dict(attempts=7))
        opts = dict(version=S.VERSION, mode='current', policy='dependency', max_end=None)
        result = L.choose(b, cc, opts)
        self.assertEqual(A.check_choice(b, cc, opts, result), 'INVALID')
        pin = A._VerifiedInputs(b, cc, opts, [A.digest(b)])
        self.assertEqual(A.check_choice(b, cc, opts, result, _verified=pin), 'MATCHED')
        for record, key, value in [(b['shadow'],'actual_addresses',[False]),
                                   (opts,'max_end',32),(opts,'policy','geometry'),
                                   (cc['study'],'attempts',True)]:
            old = record[key]
            record[key] = value
            self.assertEqual(A.check_choice(b, cc, opts, L.choose(b,cc,opts),
                                            _verified=pin), 'INVALID')
            record[key] = old
        self.assertEqual(A.check_choice(b, cc, opts, result, _verified=vars(pin)), 'INVALID')

    def test_verified_order(self):
        entities = [dict(ordinal=i, state={'valid':True}) for i in range(3)]
        checked = list(map(A.digest, entities))
        for trials in (entities[2:], entities[:0:-1], deepcopy(entities[1:])):
            if trials == entities[1:]:
                trials[1]['state']['valid'] = 1
            with self.assertRaises(ValueError):
                A._VerifiedInputs(entities[0], {'trials':trials}, {}, checked)

    def setUp(self):
        self.a = dict(object='f', module='m', worker=4, tls='t', core=0, lifetime=7,
                      epoch=2, accepted=True, pair=[5,7], mode='current')
        self.b = dict(self.a, pair=[5,8])

    def test_scoped_writes(self):
        for name in ('round','saturate','configure','lane_mask','wide_metadata'):
            out = S.propagate(self.a, self.b, 10, [name])
            self.assertEqual(out['status'], 'UNKNOWN' if name == 'wide_metadata' else 'CONDITIONAL')
        for name in ('wide_control','borrowed_command','foreign_issue','sync_reset',
                     'command_reset','reentry','marker','callback'):
            self.assertEqual(S.propagate(self.a,self.b,10,[name])['status'],'UNKNOWN')
        self.assertEqual(S.propagate(self.a,dict(self.b, lifetime=8),10,[])['status'],'INVALID')

    def test_reset_while_active(self):
        old = dict(pair=[4,6],origin='before',generation=1)
        a,b = [dict(t,mode='snapshot',sample=old) for t in (self.a,self.b)]
        for threshold in (5,8):
            ret = S.propagate(a,b,threshold,[])
            self.assertEqual(ret['status'],'UNKNOWN')
            self.assertIn('snapshot',ret['affected'])
            self.assertNotIn('active',ret['affected'])
        self.assertEqual(S.propagate(a,b,7,[])['status'],'CONDITIONAL')
        self.assertEqual(S.propagate(a,b,7,['refresh'])['status'],'INVALID')
        self.assertEqual(S.propagate(dict(a,accepted=False),b,7,[])['status'],'UNKNOWN')
