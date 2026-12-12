# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent stage probes and class constraints. Synthetic, no TVM import."""
from copy import deepcopy
import importlib
import unittest

from test_rv_mixed import K, M, S, V, graph, grouped, options, pkg

O = importlib.import_module(pkg.__name__+'.rv_mixed_completion')
F = importlib.import_module(pkg.__name__+'.rv_native_facts')


def sample():
    ops = []
    for i,(kind, reads, dest) in enumerate([('load',['GA'],'L0'),('load',['GB'],'L1'),
                                            ('add',['L0','L1'],'L2'), ('store',['L2'],'GC')]):
        fields = {k:[str(i)] for k in sorted(O.FIELDS[kind])}
        if kind=='add':
            fields.update({'CFG:satu':['0','false'], 'CFG:round_mode':['0']})
        ops.append(dict(name=str(i), kind=kind, fields=fields, reads=reads, dest=dest))
    return dict(profile='P1', credits=2, limits={'dma':2,'arithmetic':2}, issued=ops,
                source=deepcopy(ops), groups=[[0,1],[2],[3]], prefixes=[[0,1],[0,1,2],[0,1,2,3]])


class Staged(unittest.TestCase):
    def test_history_and_boundaries(self):
        c = sample()
        for opt in ({}, {'history':True}, {'credit_at_publish':True}):
            res = O.explore(c, **opt)
            self.assertEqual(res['status'], O.VALID)
            self.assertEqual(res['completion_orders'], 2)
            self.assertEqual(res['atomic']['permutations'], 2)
            self.assertEqual(res['distinct_outputs'], 1)
        for opt in ({'max_states':8},{'max_transitions':9}):
            self.assertEqual(O.explore(c, **opt)['status'], 'BOUNDED')

    def test_prefix_and_rights(self):
        for k in O.RELAX:
            r = O.explore(sample(),weaken=k)
            self.assertEqual(r['status'],'INVALID', k)
            self.assertTrue(r['prefix'])
        for prefix in ([1,0],[0,1,2],[0],[0,True]):
            c = sample()
            c['prefixes'][0] = prefix
            self.assertEqual(O.explore(c)['status'],'INVALID')

    def test_descriptors_and_data(self):
        c = sample()
        c['profile']='P0'
        self.assertEqual(O.explore(c)['reason'],'configuration_live')
        c = sample()
        c['issued'][2]['reads'].reverse()
        self.assertEqual(O.explore(c)['reason'],'wrong_input')
        for field in ['CFG:satu','CFG:round_mode']:
            c = sample()
            c['issued'][2]['fields'][field]=['1']
            self.assertEqual(O.explore(c)['reason'],'numeric mode')
        c = sample()
        del c['issued'][0]['fields']['TR9']
        self.assertEqual(O.explore(c)['reason'],'partial configuration')
        c = sample()
        c['limits']['dma']=1
        self.assertEqual(O.explore(c)['reason'],'credit_unavailable')

    def test_source_preservation_and_bad_shape(self):
        for key in sample():
            c = sample()
            c[key] = None
            self.assertEqual(O.explore(c)['status'],'INVALID')
        c = sample()
        c['groups'] = [[0],[1,2],[3]]
        c['prefixes'][0]=[0]
        self.assertEqual(O.explore(c)['reason'],'wrong_input')

    def test_search_resource_identity(self):
        tight = options(adaptive=True, class_limits={'tensor_dma':1,'tensor_arithmetic':1})
        p,c,x = M.project(graph(),tight)
        pools, stats, _ = M._candidate_sets(p,c,x,tight)
        rows, best, _ = M.compare(p,c,x,tight,pools)
        self.assertTrue(best[0]['metrics']['cross'])
        self.assertLessEqual(stats['attempts'],4096)
        self.assertEqual(len(stats['expansion']),8)
        for row in rows:
            if row['eligible']:
                self.assertEqual(row['metrics']['peak_by_class']['tensor_dma'],1)
        q = grouped(p,[['A0','B0'],['C0'],['S0'],['A1'],['B1'],['C1'],['S1']])
        self.assertIn('class_command_limit_exceeded',
                      [x['rule'] for x in V.verify_plan(p,q,c,x).as_dict()['violations']])
        x['resources']['class_outstanding']['tensor_dma']=2
        self.assertEqual(S.check_events(p,q,c,x)['status'],'INVALID')
        with self.assertRaises(ValueError):
            M.compare(p,c,x,tight,pools)
        with self.assertRaises(ValueError):
            options(class_limits={'tensor_dma':True,'tensor_arithmetic':1})

    def test_search_limit_complete_alternatives(self):
        cfg=options(adaptive=True,attempts=1)
        args=M.project(graph(),cfg)
        pools, stats, _=M._candidate_sets(*args,cfg)
        self.assertEqual(stats['attempts'],1)
        self.assertTrue(stats['limited'])
        self.assertFalse(pools[1])
        _, ranked, _=M.compare(*args,cfg,pools)
        self.assertTrue(ranked)
        self.assertTrue(all(r['pool']==0 and r['plan_status']==K.VALID for r in ranked))

    def test_reservation_no_record_input(self):
        prob=dict(alignment=64,buffers=[dict(size=64),dict(size=128),dict(size=64)])
        self.assertEqual(F.independent_reservation(prob,dict(reserved=[[0,65],[256,300]])),
                         [128,320,448])
        for key in ['execution_allowed','board_allowed','production_schedule_applied']:
            with self.assertRaises(ValueError):
                K.reject_permissions([{'nested':{key:0}}])
        with self.assertRaises(ValueError):
            F.unique([('slot',1),('slot',2)])
        for value in [False, 0, -1, '01', '1.0']:
            with self.assertRaises(ValueError):
                F.decimal(value)


if __name__ == '__main__':
    unittest.main()
