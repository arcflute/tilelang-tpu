# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Synthetic fixtures only. No TVM import, SDK fact or execution permit."""
from copy import deepcopy
import importlib
from itertools import permutations, product
import unittest

from test_rv_plan_verify import A, T, C, V, L, pkg, native

M = importlib.import_module(pkg.__name__+'.rv_mixed_preview')
K = importlib.import_module(pkg.__name__+'.rv_mixed_check')
S = importlib.import_module(pkg.__name__+'.rv_shadow_schedule_check')


def graph(n=2):
    tasks = []
    for i in range(n):
        def external(k, mode):
            return A(k, mode, 'GMEM', ((0,4),(i*32,i*32+32)))

        def local(k, mode):
            return A(k+str(i), mode, 'LMEM', ((0,4),(0,32)),
                     native=native('xyz'.index(k)*64, input_lexical_scope=k, alignment=64,
                                   envelope='all_lanes_conservative'))

        def add(name, args, fields, compute=False):
            tasks.append(T(name+str(i), name, 'tl.tpu.add' if compute else 'tl.tpu.copy',
                           tuple(args), tuple(A('state:'+s,3,'configuration') for s in fields),
                           (('loop',i),), source={'execution_condition':'finite_unconditional',
                           'implicit_scratch':'none_emitted_for_supported_Copy_Add; SDK internals UNKNOWN'},
                           resource='tensor_arithmetic' if compute else 'tensor_dma'))
        add('A',[external('L',1),local('x',2)],['GR32','TR9'])
        add('B',[external('R',1),local('y',2)],['GR32','TR9'])
        add('C',[local('z',2),local('x',1),local('y',1)],['TR8','TR9','TR10','CFG:satu','CFG:round_mode'],True)
        add('S',[local('z',1),external('O',2)],['TR8','GR32'])
    scope = dict(target='tpu -mcpu=bm1690e', programming_model='rv', runtime_mode='cmodel',
                 sdk_id=None,code_id='fixture')
    return L.program_from_tasks(tasks,scope,final_wait=True)


def options(**kw):
    return M._options(dict(dict(scenario='P1',budget=256,credits=2,reserved=[]),**kw))


def grouped(p, groups):
    q = L.original_plan(p)
    es, prior = [], []
    for group in groups:
        for n in group:
            es.extend([dict(kind='configure',task=n),dict(kind='issue',task=n)])
            prior.append(n)
        es.append(dict(kind='wait',rule='all',coverage_model='all_prior_tasks',covers=list(prior)))
    q['events'] = es
    return q


class MixedTests(unittest.TestCase):
    def test_short_exhaustive_orders_and_boundaries(self):
        # Every permutation and cut mask on a one-tile graph, single versions.
        cfg = options()
        p,c,x = M.project(graph(1),cfg)
        accepted = []
        for order in permutations([t['name'] for t in p['tasks']]):
            for mask in product([True,False],repeat=3):
                groups = [[order[0]]]
                for n,cut in zip(order[1:],mask):
                    if cut:
                        groups.append([])
                    groups[-1].append(n)
                if max(map(len,groups)) > 2:
                    continue
                q = grouped(p,groups)
                if V.verify_plan(p,q,c,x).as_dict()['status'] == K.VALID:
                    accepted.append(len(groups))
        self.assertEqual(min(accepted),3)
        plans,_ = M.beam(p,c,x,cfg)
        self.assertEqual(min(sum(e['kind']=='wait' for e in q['events']) for q in plans),min(accepted))

    def test_direction_and_data_lease(self):
        for scenario, expected in [('P0',(False,False)),('P1',(True,False)),('P2',(True,True))]:
            p,c,x = M.project(graph(),options(scenario=scenario))
            for pair,ok in zip((['S0','C1'],['C1','S0']), expected):
                q = grouped(p,[['A0'],['B0'],['C0'],['A1'],['B1'],pair,['S1']])
                q['allocations']['z1/v0']['native']['address'] = 192
                self.assertEqual(S.check_events(p,q,c,x)['status'],K.VALID if ok else 'INVALID')
                q['allocations']['z1/v0']['native']['address'] = 128
                self.assertEqual(S.check_events(p,q,c,x)['status'],'INVALID')

    def test_fields_bound_to_scope_opcode_and_all_accesses(self):
        p,c,x = M.project(graph(),options())
        key = 'configuration_read_complete_on_issue_return'
        self.assertFalse(C.returned_configuration(p['tasks'][2],p,c))
        self.assertTrue(C.returned_configuration(p['tasks'][0],p,c))
        for change in [lambda f:f.update(value=['state:GR32','state:TR9']),lambda f:f.update(value=[]),lambda f:f.update(value=['state:TR9']),
                       lambda f:f.pop('source'),lambda f:f['source'].__setitem__(0,'other')]:
            changed = deepcopy(c)
            change(changed['facts'][key])
            self.assertFalse(C.returned_configuration(p['tasks'][0],p,changed))
            with self.assertRaises(ValueError):
                K.check_projection(graph(),p,changed,x)

    def test_reject_unknown_alias_control_scratch_and_arity(self):
        for change in [lambda t:t.update(unknown=['side_effect']),
                       lambda t:t['source'].update(implicit_scratch='unknown'),
                       lambda t:t['source'].update(execution_condition='conditional'),
                       lambda t:t['accesses'][0].update(may_alias=True),
                       lambda t:t.update(accesses=t['accesses'][:-1]),
                       lambda t:t.update(accesses=t['accesses']+t['accesses'][:1])]:
            source=graph()
            change(source['tasks'][2])
            with self.assertRaises(ValueError):
                M.project(source,options())

    def test_projection_cannot_change_target_or_release_other_operations(self):
        real = graph()
        for key, value in [('programming_model','tpu-kernel'), ('target','tpu -mcpu=other'),
                           ('runtime_mode','device')]:
            other = deepcopy(real)
            other['scope'][key] = value
            p,c,x = M.project(other,options())
            with self.assertRaises(ValueError):
                K.check_projection(other,p,c,x)
        p,c,x = M.project(real,options())
        fields = c['facts']['configuration_read_complete_on_issue_return']
        fields['source'][2] = 'tl.tpu.add'
        self.assertFalse(C.returned_configuration(p['tasks'][0],p,c))
        self.assertFalse(C.returned_configuration(p['tasks'][2],p,c))
        with self.assertRaises(ValueError):
            K.check_projection(real,p,c,x)

    def test_wire_intervals_and_candidate_slots(self):
        cfg = options(reserved=[[192,256]],budget=256)
        p,c,x = M.project(graph(),cfg)
        plans, stats = M.beam(p,c,x,cfg)
        self.assertTrue(plans)
        for q in plans:
            for a in q['allocations'].values():
                if a['space']=='LMEM':
                    self.assertNotEqual(a['native']['address'],192)

    def test_independent_inputs_and_no_grant(self):
        source=graph()
        cfg=options()
        p,c,x=M.project(source,cfg)
        plans,_=M.beam(p,c,x,cfg)
        self.assertGreater(len(plans),1)
        snapshot=C.digest([source,p,c,x,plans[1:]])
        plans[0]['events'][0].clear()
        self.assertEqual(snapshot,C.digest([source,p,c,x,plans[1:]]))
        for change in [lambda t:t.update(states=t['states'][:-1]),lambda t:t.update(operation='tl.tpu.mul'),
                       lambda t:t['accesses'][1].update(storage='other')]:
            projected=deepcopy(p)
            change(projected['tasks'][2])
            with self.assertRaises(ValueError):
                K.check_projection(source,projected,c,x)
        with self.assertRaises(ValueError):
            options(placement_budget=257)
        with self.assertRaises(ValueError):
            options(execution_allowed=True)

    def test_pool_order_signatures_duplicates_and_cached_verdicts(self):
        cfg=options(width=3)
        p,c,x=M.project(graph(),cfg)
        pools,_,_=M._candidate_sets(p,c,x,cfg)
        _,ranked,_=M.compare(p,c,x,cfg,pools)
        changed=deepcopy(pools)
        for rows in changed:
            rows.reverse()
        with self.assertRaises(ValueError):
            M.compare(p,c,x,cfg,changed)
        for rows in changed:
            for i,row in enumerate(rows):
                row['index']=i
                row['binding']=C.digest([[C.digest(k) for k in (p,c,x)],i,row['strategy'],row['plan']])
                row['verification']={'status':'INVALID'}
        _,other,_=M.compare(p,c,x,cfg,changed)
        self.assertEqual([z['schedule_digest'] for z in ranked],[z['schedule_digest'] for z in other])
        self.assertLessEqual(len(other),sum(map(len,pools)))
        with self.assertRaises(ValueError):
            M.compare(p,c,{**x,'scope':{}},cfg,pools)

    def test_bounded_search_and_no_implicit_relaxation(self):
        cfg=options(attempts=1)
        p,c,x=M.project(graph(8),cfg)
        self.assertTrue(M.beam(p,c,x,cfg)[1]['limited'])
        with self.assertRaises(ValueError):
            M.project(graph(9),cfg)
        for bad in [dict(credits=3),dict(width=0),dict(budget=True),dict(attempts=4097)]:
            with self.assertRaises(ValueError):
                options(**bad)


if __name__ == '__main__':
    unittest.main()
