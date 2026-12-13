# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Control search, residual state and refresh tests without TVM."""
import importlib
import unittest
from itertools import combinations

from test_rv_mixed import pkg

B = importlib.import_module(pkg.__name__+'.rv_snapshot_scope')
V = importlib.import_module(pkg.__name__+'.rv_snapshot_check')
I = importlib.import_module(pkg.__name__+'.rv_issue_samples')


def request(actions):
    return dict(version=V.VERSION,domain='synthetic_test',actions=actions,plans=256,
                excluded=[],conditions=dict.fromkeys(V.GUARDS,True))


def trajectory(groups):
    out = []
    n = 0
    pair = [24,23]
    for g, members in enumerate(groups):
        for j, source in enumerate(members):
            side = int(j==0)
            out.append(dict(source=source,rank=len(out),side=side,before=pair[:],group=g,
                            configure=n,issue=n+1,marker=n+2*(len(members)-j)))
            n += 2
            pair[side] += 1
            out[-1]['after'] = pair[:]
        n += 1
    return out


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.groups = [[0],[1],[4,2],[3],[5],[8,6],[7],[9],[12,10],[11],[13],[16,14]]
        self.points = trajectory(self.groups)
        self.pos = [i for i,g in enumerate(self.groups) if len(g)==2]
        self.before = [self.groups[i] for i in self.pos]

    def test_all_budgets_and_incomparable_frontier(self):
        for budget in range(10):
            args = request(budget)
            rows,frontier,i,limited = B._search(self.points,self.pos,'artifact',args,self.before)
            self.assertFalse(limited)
            subsets = [s for n in range(budget//2+1) for s in combinations(self.before,n)]
            expected = [[e for e in self.before if e not in s] for s in subsets]
            self.assertEqual([r['edges'] for r in rows],expected)
            self.assertEqual(len(rows[i]['edges']),len(self.before)-budget//2)
            self.assertEqual(len(frontier),len(rows))
            self.assertEqual(V._enumerate(self.pos,self.before,args,self.groups),(rows,i,False))

    def test_residual_is_not_a_restore(self):
        controls = B._materialize(self.points,self.pos[:2],'graph')
        actions,reads,edges,last = B._consume(self.points,controls)
        self.assertEqual([x[1] for x in actions[:4]],
                         ['read_pair','set_selector','commit','clear_selector_after_return'])
        self.assertEqual(last['generation'],2)
        self.assertEqual(reads[-1]['resident'],last)
        self.assertFalse(reads[-1]['active'])
        self.assertEqual(edges,self.before[2:])
        with self.assertRaises(ValueError):
            B._consume(self.points,controls[:-1])

    def test_order_identity_and_marker(self):
        a,b = self.points[2:4]
        entity = dict(object='o',module='m',worker=2,tls='w',core=1,lifetime=3,epoch=7)
        old = dict(pair=a['before'],origin='open',generation=1)
        state = dict(entity,pair=a['before'],mode='snapshot',accepted=True,sample=old)
        changed = dict(state,pair=b['before'])
        self.assertEqual(I.propagate(state,changed,90,['marker'])['status'],'UNKNOWN')
        self.assertEqual(I.propagate(state,changed,90,['refresh'])['status'],'INVALID')
        changed['sample'] = dict(pair=b['before'],origin='after_issue',generation=2)
        self.assertEqual(I.propagate(state,changed,90,['refresh'])['status'],'CONDITIONAL')
        self.assertEqual(I.propagate(state,changed,90,['incomplete_refresh'])['status'],'INVALID')
        changed['sample'] = old
        self.assertEqual(I.propagate(state,changed,90,['incomplete_refresh'])['status'],'UNKNOWN')

    def test_missing_grants(self):
        r = dict(sampling=True)
        for key in V.GUARDS:
            for v in (False,None):
                opt = request(2)
                opt['conditions'][key] = v
                V.validate(opt)
                self.assertEqual(B._available(r,'current',opt)[0],[])
        for mode in I.MODES:
            if mode!='current':
                self.assertEqual(B._available(r,mode,request(2))[0],[])
        for k,v in [('actions',True),('plans',0),('excluded',[1,1]),('domain','real'),
                    ('conditions',{}),('conditions',dict.fromkeys(V.GUARDS,1))]:
            with self.assertRaises(ValueError):
                V.validate(dict(request(2),**{k:v}))

    def test_prefix_bounded(self):
        args = dict(request(8),plans=3)
        rows,_,i,limit = B._search(self.points,self.pos,'artifact',args,self.before)
        self.assertTrue(limit)
        self.assertEqual(V._enumerate(self.pos,self.before,args,self.groups),(rows,i,True))
        self.assertEqual(len(rows),3)
        self.assertEqual(len(rows[i]['groups']),1)

    def test_data_cut_cannot_use_null_witnesses(self):
        tiny = dict(groups=[], issued=[])
        V._enabled(tiny, [], [], [])
        for value in (None, {}, False):
            with self.assertRaises(ValueError):
                V._enabled(tiny, [], [], value)
