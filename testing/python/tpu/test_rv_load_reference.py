# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
import importlib
import unittest
from test_rv_mixed import pkg

S = importlib.import_module(pkg.__name__+'.rv_issue_samples')


class ResidentPair(unittest.TestCase):
    def setUp(self):
        self.sample = dict(generation=2, pair=[12,39], origin='prior')
        self.a = dict(module='m', worker=0, core=0, tls='t', object='f', lifetime=1,
                      epoch=2, mode='snapshot', pair=[12,39], accepted=True, sample=self.sample)
        self.b = dict(self.a, mode='current', pair=[12,40])

    def check(self, expected, events=('disable',), threshold=100, **changes):
        row = S.residue(self.a, dict(self.b, **changes), threshold, list(events))
        self.assertEqual(expected, row['status'], row)
        self.assertIs(row['execution_allowed'], False)
        self.assertEqual('UNKNOWN', row['unobservable'])

    def test_close_leaves_bytes_and_generation(self):
        self.check('CONDITIONAL')
        self.check('INVALID', sample=dict(self.sample, generation=3))
        self.check('INVALID', sample=dict(self.sample, pair=[12,40]))
        self.check('INVALID', sample=False)
        self.check('INVALID', sample=dict(self.sample, generation=True))
        self.check('INVALID', sample=dict(self.sample, origin='other'))
        del self.b['sample']
        self.check('UNKNOWN')

    def test_clobber_and_missing_identity(self):
        for writer in ('callback','marker','command_reset','reentry','incomplete_refresh'):
            self.check('UNKNOWN', (writer,'disable'))
        self.check('UNKNOWN', threshold=12)
        self.check('UNKNOWN', threshold=40)
        self.check('INVALID', lifetime=3)
        self.check('UNKNOWN', worker=None)
        self.check('UNKNOWN', worker=None, sample=dict(self.sample,generation=3))

    def test_resample_then_disable(self):
        events = ['refresh','disable']
        self.check('INVALID', events)
        new = dict(generation=3,pair=[12,40],origin='after_issue')
        self.check('CONDITIONAL', events, sample=new)
        self.check('INVALID', events, sample=dict(new, generation=2))
        self.check('INVALID', ['incomplete_refresh','disable'], sample=new)
        self.check('UNKNOWN', ['callback',*events], sample=new)

    def test_legacy_is_an_active_read_only(self):
        self.assertEqual(S.propagate(self.a,dict(self.b,sample=False),100,['disable'])['status'],
                         'CONDITIONAL')
