# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
import importlib
import unittest

from test_rv_mixed import pkg

S = importlib.import_module(pkg.__name__+'.rv_issue_samples')
D = importlib.import_module(pkg.__name__+'.rv_dependency_trace')


class Samples(unittest.TestCase):
    def setUp(self):
        self.a = dict(object='F', module='kernel', worker=1, tls='T', core=0, lifetime=1,
                      epoch=2, accepted=True, pair=[12,39], mode='current')
        self.b = dict(self.a, pair=[12,40])

    def test_local_counter_scope(self):
        a = dict(object='F', worker=1, epoch=2, accepted=True, mode='current',
                 module='kernel', core=0, lifetime=1, snapshot_generation=3, dma=39, arithmetic=12)
        for k,v in [('core',1), ('module','other'), ('lifetime',2)]:
            self.assertEqual(D.sample_pair(a,dict(a, **{k:v}, dma=40),255),'RELATIVE_ONLY')
            self.assertEqual(S.transition(self.a,dict(self.b, **{k:v}),255,[]),'INVALID')
        for k,v in [('tls','t2'),('object','F2'),('core',False),('pair',[12,40.0]),
                    ('epoch',3),('accepted',1),('proven',True)]:
            self.assertEqual(S.transition(self.a,dict(self.b, **{k:v}),255,[]),'INVALID')
        self.assertEqual(S.transition(self.a,self.b,39,[]),'CONDITIONAL')
        for t in (None,12,40):
            self.assertEqual(S.transition(self.a,self.b,t,[]),'UNKNOWN')
        for event in ('reset','marker','wide_store','unknown_writer','tls_rebind','incomplete_refresh'):
            self.assertEqual(S.transition(self.a,self.b,255,[event]),'UNKNOWN')
        self.assertEqual(S.transition(dict(self.a,worker=None),self.b,255,[]),'UNKNOWN')

    def test_identical_bits_new_generation(self):
        s = dict(origin='prior',pair=[12,40],generation=1)
        a = dict(self.a,mode='snapshot',sample=s)
        b = dict(self.b,mode='snapshot',sample=s)
        changed = dict(b,sample=dict(s,origin='after_issue',generation=2))
        for post,events,status in (
            (b,[], 'CONDITIONAL'), (b,['refresh'],'INVALID'),
            (changed,[], 'INVALID'), (changed,['refresh'],'CONDITIONAL'),
            (dict(b,sample=dict(s,origin='different')),[],'INVALID'),
            (dict(b,sample=dict(s,generation=5)),['refresh'],'INVALID'),
            (dict(b,sample=None),[],'UNKNOWN'), (self.b,['disable'],'CONDITIONAL'),
            (dict(self.b,mode='history'),['enable_history','refresh'],'CONDITIONAL')):
            self.assertEqual(S.transition(a,post,255,events),status)
        self.assertEqual(S.transition(self.a,self.b,255,[]),'CONDITIONAL')

    def test_opt_in(self):
        o = dict(version=S.VERSION,mode='unknown',policy='geometry',max_end=None)
        S.validate(o)
        for k,v in [('mode','device'),('policy','production'),('max_end',True),
                    ('max_end',0),('execution_allowed',True)]:
            with self.assertRaises(ValueError):
                S.validate({**o,k:v})
