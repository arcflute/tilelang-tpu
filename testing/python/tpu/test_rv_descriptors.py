# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Explicit synthetic fixtures. No compiler or SDK imports."""
from copy import deepcopy
import importlib
import unittest

from test_rv_staged import O, sample
from test_rv_mixed import M, V, graph, options, pkg

D = importlib.import_module(pkg.__name__+'.rv_descriptor_lifetime')


def two_tiles():
    c = sample()
    for side in ('issued', 'source'):
        ops = c[side]
        for op in deepcopy(ops):
            op['name'] = str(len(ops))
            if op['kind'] == 'load':
                op['reads'][0] += '_next'
            if op['kind'] == 'store':
                op['dest'] += '_next'
            ops.append(op)
        ops[4]['dest'] = ops[6]['reads'][0] = 'L3'
    c['groups'] = [[0,1], [4,2], [3,5], [6], [7]]
    c['prefixes'] = [sum(c['groups'][:g+1], []) for g in range(5)]
    return c


class LastRead(unittest.TestCase):
    def test_paths(self):
        c = two_tiles()
        for weak, delay, pending, block in [
                ('source', ['release1',2], [(2,1)], 1), ('target', ['target_reusable',1], [], 0)]:
            witness = O.directed(c, delay, weak)
            self.assertEqual(witness['detail'], [5, 'L1', 1, pending])
            self.assertEqual(witness['reason'], 'slot_live')
            self.assertEqual(O.directed(c, delay)['detail'], ['leave_wait',block])
            for key in ('enabled', 'masks', 'taken'):
                bad = deepcopy(witness)
                bad['route'][1][key].pop()
                self.assertEqual(O.directed(c,delay,weak,transcript=bad)['reason'],
                                 'altered path or state')
            self.assertEqual(O.explore(c,weaken=weak,max_states=256)['status'], 'BOUNDED')

    def test_counterfactuals_do_not_rename_GR(self):
        c = two_tiles()
        self.assertEqual(O.sensitivity(c,'virtual')['reason'], 'configuration_live')
        c.update(groups=[[0],[1],[4,2],[3],[5],[6],[7]])
        c['prefixes'] = [sum(c['groups'][:g+1], []) for g in range(7)]
        self.assertEqual(O.sensitivity(c,'held')['reason'], 'configuration_live')
        for mode in ('virtual','load_TR_return'):
            result = O.sensitivity(c,mode)
            self.assertEqual(result['status'], O.VALID)
            self.assertEqual(result['loads'], [4])
            self.assertEqual(result['completion_orders'], 2)
        self.assertIn('TR9', c['issued'][4]['fields'])

    def test_last_read_never_grants_rights(self):
        r = dict(logical='TR9', direction='load', role='dst', generation=2)
        for gap in ('escaping_reference','unknown_callback','abnormal_exit','unmatched_build'):
            x = D.audit_load(r,r,{gap:True,'read_fields':['address'],'proven':True})
            self.assertIn(gap,x['gaps'])
            self.assertIn('shape',x['missing'])
            self.assertEqual(x['status'],'UNKNOWN')
        for key in ('old_generation_read','early_overwrite','claimed_data_release'):
            self.assertEqual(D.audit_load(r,r,{key:True})['status'],'INVALID')
        for patch in ({'generation':True},{'direction':'add'},{'role':'src'}):
            self.assertEqual(D.audit_load({**r,**patch},r,{})['status'],'INVALID')


def pool(*ids, **kw):
    return {**dict(version='synthetic-load-tr-v1', registers=list(ids), excluded=[],
                   reserved=[], occupied=[]), **kw}


class DescriptorPlans(unittest.TestCase):
    def search(self, resource, **extra):
        cfg = options(scenario='P0', descriptor_pool=resource, adaptive=True,
                      class_limits={'tensor_dma':1,'tensor_arithmetic':1}, **extra)
        p,c,ctx = M.project(graph(), cfg)
        pools,stats,_ = M._candidate_sets(p,c,ctx,cfg)
        rows,ordered,ctrl = M.compare(p,c,ctx,cfg,pools)
        self.assertEqual(stats['attempts'], stats['configuration_checks'])
        self.assertLessEqual(stats['attempts'], cfg['attempts'])
        self.assertTrue(ctrl['eligible'])
        return p,c,ctx,ordered[0]

    def test_non_capture(self):
        for k in (11,17,31):
            p,c,ctx,row = self.search(pool(k))
            self.assertIs(c['facts']['configuration_capture_at_issue']['value'], False)
            self.assertEqual(row['metrics']['cross'],1)
            self.assertEqual(list(row['plan']['load_tr'].values()),[k])
            for bad in ({}, {'C0':k},dict.fromkeys(row['plan']['load_tr'],k+1)):
                q = dict(row['plan'],load_tr=bad)
                self.assertEqual(V.verify_plan(p,q,c,ctx).as_dict()['status'],'INVALID')
            for changed in (dict(ctx,descriptor_pool=pool()),dict(ctx,domain='real')):
                self.assertEqual(V.verify_plan(p,row['plan'],c,changed).as_dict()['status'],'INVALID')

    def test_blocked_pool(self):
        for a in (pool(), pool(11,occupied=[11]), pool(11,reserved=[11]), pool(11,excluded=[11])):
            row = self.search(a)[-1]
            self.assertEqual(row['metrics']['cross'],0)
            self.assertNotIn('load_tr',row['plan'])
        self.assertNotIn('load_tr',self.search(pool(11),attempts=1)[-1]['plan'])

    def test_reject_pool(self):
        for a in (pool(True),pool(8),pool(10),pool(32),pool(7),pool(12.0),pool(11,11),
                  pool(11,12),pool(12,reserved=[11]),pool(11,version='real'),pool(11,proven=True)):
            with self.assertRaises(ValueError):
                options(scenario='P0',descriptor_pool=a)
        with self.assertRaises(ValueError):
            options(scenario='P1',descriptor_pool=pool(11))
