# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
import importlib
from itertools import product
import unittest

from test_rv_mixed import pkg

S = importlib.import_module(pkg.__name__ + '.rv_issue_samples')


class WriterEffects(unittest.TestCase):
    def setUp(self):
        self.a = dict(module='m', worker=0, core=0, tls='tls', object='f', lifetime=1,
                      epoch=1, pair=[12,39], mode='current', accepted=True)
        self.b = dict(self.a, pair=[12,40])

    def test_conditional_writes(self):
        for effects, change, status in (
            (['wide_control'], {}, 'UNKNOWN'),
            (['wide_control'], dict(mode='history'), 'UNKNOWN'),
            (['marker'], dict(mode='history'), 'UNKNOWN'),
            (['foreign_issue'], dict(pair=[12,41]), 'UNKNOWN'),
            ([], dict(mode='history'), 'INVALID'),
            (['configure'], dict(pair=[12,41]), 'INVALID'),
            (['marker'], dict(lifetime=2), 'INVALID'),
            (['callback'], dict(object='other'), 'INVALID'),
            (['foreign_issue'], dict(mode='history'), 'INVALID'),
            (['wide_control'], dict(pair=[12,41]), 'INVALID'),
            (['wide_metadata'], dict(mode='history'), 'INVALID'),
            (['command_reset'], dict(mode='history'), 'INVALID'),
            (['incomplete_refresh'], dict(mode='snapshot'), 'UNKNOWN'),
            (['borrowed_command','disable'], {}, 'UNKNOWN'),
            (['wide_control','enable_history'], dict(mode='history'), 'CONDITIONAL'),
            (['enable_history','wide_control'], {}, 'UNKNOWN'),
            (['wide_metadata','disable'], {}, 'CONDITIONAL'),
            (['callback','disable'], {}, 'UNKNOWN'),
        ):
            r = S.propagate(self.a,dict(self.b,**change),100,effects)
            self.assertEqual(r['status'],status,(effects,r))
            if effects==['wide_control']:
                self.assertEqual(r['affected'], ['instruction_bit','selector'])
            self.assertEqual(r['real'],'UNKNOWN')

    def test_independent_writer_product(self):
        # Enumerate possibilities for each bit/word instead of applying an
        # unconditional equation after forgetting an uncertain store.
        effects = ('configure','wide_control','foreign_issue','callback')
        for x,y,higher,history in product(effects,effects,(False,True),(False,True)):
            unknown = 'callback' in (x,y)
            possible = set(product(
                (39,40,41) if unknown or 'foreign_issue' in (x,y) else (40,),
                ('current','history') if unknown or 'wide_control' in (x,y) else ('current',)))
            target = (40+int(higher), 'history' if history else 'current')
            out = S.propagate(self.a,dict(self.b,pair=[12,target[0]],mode=target[1]),100,[x,y])
            self.assertEqual(out['status'], 'INVALID' if target not in possible else
                             'UNKNOWN' if len(possible)>1 else 'CONDITIONAL')

    def test_threshold_and_refresh(self):
        for threshold, status in [(40,'UNKNOWN'),(12,'UNKNOWN'),(39,'CONDITIONAL')]:
            self.assertEqual(S.propagate(self.a,self.b,threshold,[])['status'],status)
        old = dict(generation=3,origin='prior',pair=[12,40])
        a,b = [dict(z,mode='snapshot',sample=old) for z in (self.a,self.b)]
        self.assertEqual(S.propagate(a,b,100,['refresh'])['status'],'INVALID')
        b['sample'] = dict(old,generation=4,origin='after_issue')
        self.assertEqual(S.propagate(a,b,100,['refresh'])['status'],'CONDITIONAL')
        for event in ('command_reset','sync_reset','callback'):
            self.assertEqual(S.propagate(a,b,100,[event,'refresh'])['status'],'UNKNOWN')
        out = S.propagate(dict(self.a,pair=[12,2**32-1]),dict(self.b,pair=[12,0]),100,[])
        self.assertEqual(out['first_loss']['epoch'],[-1,'wrap'])
        self.assertEqual(S.propagate(dict(self.a,pair=[41,91]),
                                     dict(self.b,pair=[41,92]),100,[])['status'],'CONDITIONAL')

    def test_refresh_has_partial_information(self):
        def observed(pair,origin='after_issue',effects=('refresh',)):
            end = dict(self.b,mode='snapshot',sample=dict(pair=pair,origin=origin,generation=4))
            return S.propagate(self.a,end,100,list(effects))['status']
        self.assertEqual(observed([12,39]),'INVALID')
        self.assertEqual(observed([12,40],'unrelated'),'INVALID')
        self.assertEqual(observed([12,40]),'UNKNOWN')
        self.assertEqual(observed([12,39],effects=['refresh','foreign_issue']),'INVALID')
        self.assertEqual(observed([12,39],effects=['refresh','command_reset']),'UNKNOWN')

    def test_no_commit_is_not_an_arbitrary_store(self):
        s = dict(pair=[12,39], generation=1, origin='prior')
        old = dict(self.a,mode='snapshot',sample=s)
        new = dict(self.b,mode='snapshot',sample=dict(pair=[12,40],generation=2,origin='after_issue'))
        for events,status in ((['incomplete_refresh'],'INVALID'),
                              (['incomplete_refresh','callback'],'UNKNOWN'),
                              (['callback','incomplete_refresh'],'UNKNOWN'),
                              (['refresh','incomplete_refresh'],'UNKNOWN')):
            self.assertEqual(S.propagate(old,new,100,events)['status'],status)
