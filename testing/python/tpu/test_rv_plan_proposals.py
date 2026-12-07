# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""M3 resource/renaming/proposal tests. Pure Python, no TVM or runtime."""
from test_rv_plan_verify import A, T, C, L, V, R, SCOPE, native, access, task, prepare, run, rules, reorder, replace, pkg
from copy import deepcopy
import importlib
import itertools
import unittest
P=importlib.import_module(pkg.__name__+'.rv_plan_proposals')


def chain(n):
    return [t for i in range(n) for t in (task('w'+str(i),[access('x',2)],iteration=(('i',i),)),
                                         task('r'+str(i),[access('x',1)],iteration=(('i',i),)))]


def split_plan(n=2):
    args=prepare(chain(n));q=args[1]
    q['allocations']['x/v1']=dict(deepcopy(q['allocations']['x/v0']),version=1)
    q['allocations']['x/v1']['native']['address']=128
    for name in ('w1','r1'):q['bindings'][name]=['x/v1']
    reorder(q,['w0','w1','r0','r1'])
    return args


class M3Tests(unittest.TestCase):
    def status(self,args,want,rule=None):
        r=run(args);self.assertEqual(r['status'],want,str(r['violations']+r['obligations'])[:4000])
        if rule:self.assertIn(rule,rules(r))
        return r

    def test_capacity_counterexample_and_deletion(self):
        for capacity in (256,None):
            args=prepare([task('w',[replace(access('x',2),native=native(capacity_per_lane=64))])])
            n=args[1]['allocations']['x/v0']['native'];n['address']=128
            if capacity is None:n.pop('capacity_per_lane')
            else:n['capacity_per_lane']=capacity
            self.status(args,'INVALID','address_exceeds_trusted_capacity')

    def test_candidate_cannot_supply_missing_capacity(self):
        a=replace(access('x',2),native={'address':0,'bytes_per_lane':64,'lanes':64,'alignment':32,'layout':'per_lane'})
        args=prepare([task('w',[a])]);args[3]['resources']=R.resource_context(args[0])
        args[1]['allocations']['x/v0']['native']['capacity_per_lane']=256
        self.status(args,'INVALID','native_geometry_changed')
        args[1]['allocations']['x/v0']['native'].pop('capacity_per_lane')
        self.status(args,'UNKNOWN')

    def test_original_capacity_consistency_reserved_and_scope(self):
        a=replace(access('x',2),native=native(0,capacity_per_lane=256))
        b=replace(access('y',2,64),native=native(64,capacity_per_lane=512))
        self.status(prepare([task('x',[a]),task('y',[b])]),'INVALID','inconsistent_original_capacity')
        args=prepare([task('w',[access('x',2)])]);args[3]['resources']['reserved_per_lane']['value']=[[0,64]]
        self.status(args,'INVALID','allocation_hits_reserved_area')
        args[3]['resources']['scope']['sdk_id']='wrong'
        self.status(args,'INVALID','resource_context_identity_mismatch')

    def test_renaming_passes_without_deleting_original_dependencies(self):
        args=split_plan();p0=C.digest(args[0]);edges=deepcopy(args[1]['dependencies'])
        r=self.status(args,'VALID_UNDER_CONTRACT')
        self.assertTrue(r['renaming_checks']);self.assertFalse(r['original_order_preserved'])
        self.assertEqual(edges,args[1]['dependencies']);self.assertEqual(C.digest(args[0]),p0)
        args[1]['dependencies']=[e for e in edges if e['kind']!='WAR']
        self.status(args,'INVALID','required_dependency_missing_or_changed')

    def test_wrong_version_and_same_address_destroy_live_value(self):
        args=split_plan();args[1]['bindings']['r0']=['x/v1']
        self.status(args,'INVALID','wrong_value_or_version')
        args=split_plan();args[1]['allocations']['x/v1']['native']['address']=0
        self.status(args,'INVALID','wrong_value_or_version')

    def test_budget_counts_values_after_wait_not_historical_sum(self):
        args=split_plan();args[3]['resources']['budget_per_lane']['value']=64
        self.status(args,'INVALID','live_allocation_budget_exceeded')
        args=prepare(chain(5));args[3]['resources']['budget_per_lane']['value']=64
        self.status(args,'VALID_UNDER_CONTRACT')

    def test_recurrence_and_external_writes_not_renamed(self):
        args=prepare([task('w',[access('x',2)]),task('a',[access('x',3)]),task('b',[access('x',3)])])
        reorder(args[1],['w','b','a']);self.status(args,'INVALID','original_semantic_order_violated')
        args=prepare([task('a',[A('g',2,'GMEM',((0,4),))]),task('b',[A('g',2,'GMEM',((0,4),))])])
        reorder(args[1],['b','a']);self.status(args,'INVALID','original_semantic_order_violated')

    def test_multi_consumer_and_configuration_remain_constraints(self):
        ts=[task('w',[access('x',2)]),task('a',[access('x',1)]),task('b',[access('x',1)]),task('overwrite',[access('x',2)])]
        args=prepare(ts);reorder(args[1],['w','a','overwrite','b'])
        self.status(args,'INVALID','wrong_value_or_version')
        args=split_plan();args[2]['waits']['all']['facts']['configuration_reusable']=C.fact(False,'SYNTHETIC',['test'])
        ts=[replace(t,states=(A('TR8',3,'configuration'),)) for t in chain(2)]
        args=prepare(ts);args[2]['waits']['all']['facts']['configuration_reusable']=C.fact(False,'SYNTHETIC',['test'])
        out=P.propose_plans(args[0],args[2],args[3]);self.assertTrue(all(x['verification']['status']=='INVALID' for x in out['candidates']))

    def test_policies_and_budgets_are_structurally_different(self):
        for n in (2,5):
            args=prepare(chain(n));args[3]['resources']['budget_per_lane']['value']=128
            out=P.propose_plans(args[0],args[2],args[3]);self.assertEqual(out['status'],'COMPLETE',out['stopped'])
            by={x['strategy']:x for x in out['candidates']}
            orders={k:[e['task'] for e in x['plan']['events'] if e['kind']=='issue'] for k,x in by.items()}
            self.assertEqual(orders['ready_first'][:2],['w0','w1'])
            self.assertEqual(orders['memory_pressure'][:2],['w0','r0'])
            self.assertTrue(all(x['verification']['status']=='VALID_UNDER_CONTRACT' for x in by.values()))
            args[3]['resources']['budget_per_lane']['value']=64
            out=P.propose_plans(args[0],args[2],args[3]);by={x['strategy']:x for x in out['candidates']}
            self.assertEqual([e['task'] for e in by['ready_first']['plan']['events'] if e['kind']=='issue'],[t.name for t in chain(n)])

    def test_independent_scalar_oracle_of_all_four_task_orders(self):
        # Hand oracle: each reader must see its own literal writer, using actual
        # simulated addresses. No producer or verifier helper computes expected.
        for addresses in ((0,128),(0,0)):
            for order in itertools.permutations(('w0','r0','w1','r1')):
                args=split_plan();args[1]['allocations']['x/v1']['native']['address']=addresses[1]
                reorder(args[1],order)
                memory={};observed={}
                for n in order:
                    idx=int(n[1]);addr=addresses[idx]
                    if n[0]=='w':memory[addr]=100+idx
                    else:observed[n]=memory.get(addr)
                oracle=observed=={'r0':100,'r1':101}
                r=run(args)
                if r['status']=='VALID_UNDER_CONTRACT':self.assertTrue(oracle,(order,addresses))
                # M3 still conservatively keeps historical RAW, so not every
                # oracle-valid order is required to be accepted.
                if not oracle:self.assertEqual(r['status'],'INVALID',(order,addresses))

    def test_independence_immutable_inputs_and_stale_resources(self):
        args=prepare(chain(2));before=[C.digest(x) for x in args]
        old=P.verify_plan;P.verify_plan=lambda *_:V.ValidationResult('{"status":"UNKNOWN"}',())
        out=P.propose_plans(args[0],args[2],args[3]);P.verify_plan=old
        self.assertEqual(len(out['candidates']),3)
        for candidate in out['candidates']:self.status((args[0],candidate['plan'],args[2],args[3]),'VALID_UNDER_CONTRACT')
        self.assertEqual(before,[C.digest(x) for x in args])
        result=V.verify_plan(*args);args[3]['resources']['budget_per_lane']['value']=64
        self.assertFalse(result.is_current(*args))

    def test_dynamic_and_bounded_search_are_not_no_legal_plan(self):
        args=prepare([task('a',[A('g',1,'GMEM')])])
        out=P.propose_plans(args[0],args[2],args[3]);self.assertTrue(out['stopped']);self.assertEqual(len(out['candidates']),1)
        args=prepare(chain(5))
        out=P.propose_plans(args[0],args[2],args[3],max_steps=1);self.assertTrue(any('budget_exhausted' in x['reason'] for x in out['stopped']))
        out=P.propose_plans(args[0],args[2],args[3],max_candidates=1);self.assertEqual(len(out['candidates']),1);self.assertEqual(len(out['stopped']),2)
        self.assertEqual(P.propose_plans(args[0],args[2],args[3],max_candidates=0)['status'],'INVALID_ANALYSIS_BUDGET')

    def test_unknown_wait_rights_remain_unknown(self):
        args=prepare([task('a',[access('x',2)]),task('b',[access('x',1)])])
        args[2]['waits']['all']['facts']['target_visible_to']=C.fact()
        self.status(args,'UNKNOWN','read_before_target_visible')

    def test_real_uncertain_liveness_does_not_prove_budget_violation(self):
        tasks=[task('a',[access('x',2)]),task('b',[access('y',2,64)])]
        scope=dict(SCOPE,target='tpu -mcpu=bm1690e',sdk_id=None,runtime_mode='pcie')
        p=L.program_from_tasks(tasks,scope);q=L.original_plan(p,wait_each=True);c=C.unknown_contract(scope,['copy'])
        ctx={'domain':'real','scope':scope,'resources':R.resource_context(p,budget=64,reserved=[])}
        self.status((p,q,c,ctx),'UNKNOWN','live_allocation_budget_exceeded')

    def test_waw_renaming_and_notes_are_not_proof(self):
        args=split_plan();reorder(args[1],['w1','w0','r0','r1'])
        r=self.status(args,'VALID_UNDER_CONTRACT')
        self.assertEqual({x['kind'] for x in r['renaming_checks']},{'WAR','WAW'})
        self.assertTrue(all(x['status']=='PROVEN_UNDER_CONTRACT' for x in r['renaming_checks']))
        args=prepare(chain(2));reorder(args[1],['w0','w1','r0','r1'])
        args[1]['renaming_notes']={'all_dependencies_deletable':True}
        self.status(args,'INVALID','wrong_value_or_version')

    def test_inexact_envelope_cannot_prove_renaming(self):
        ts=[replace(t,accesses=tuple(replace(a,native=dict(a.native,envelope='all_lanes_conservative')) for a in t.accesses)) for t in chain(2)]
        args=prepare(ts);q=args[1]
        q['allocations']['x/v1']=dict(deepcopy(q['allocations']['x/v0']),version=1)
        for n in ('w1','r1'):q['bindings'][n]=['x/v1']
        reorder(q,['w0','w1','r0','r1'])
        r=self.status(args,'UNKNOWN','physical_value_preservation')
        self.assertTrue(all(x['status']=='UNRESOLVED' for x in r['renaming_checks']))

    def test_resource_deletion_growth_and_family_limits(self):
        args=prepare(chain(2));args[3].pop('resources')
        self.status(args,'UNKNOWN','resource_context_missing')
        args=prepare([task('a',[replace(access('x',2),native=native(capacity_per_lane=64))])])
        args[3]['resources']['capacity_per_lane']['value']=256
        self.status(args,'INVALID','resource_ceiling_relaxes_original')
        tasks=[task(str(i),[replace(access(str(i),2,i*64),native=native(i*64,input_lexical_scope='same-original-allocation'))]) for i in range(3)]
        self.status(prepare(tasks),'INVALID','input_allocation_family_slot_limit_exceeded')
        args=prepare(chain(2));result=V.verify_plan(*args)
        for key in ('capacity_per_lane','budget_per_lane','reserved_per_lane'):
            ctx=deepcopy(args[3]);ctx['resources'][key]=C.fact()
            self.assertFalse(result.is_current(args[0],args[1],args[2],ctx))

    def test_projection_is_explicit_and_bound_to_source(self):
        args=prepare(chain(2));original=C.digest(args[0])
        p,c,ctx=P.synthetic_projection(args[0],capacity=262144,budget=128)
        self.assertEqual(p['projection']['source_program_digest'],original)
        self.assertEqual(C.digest(args[0]),original)
        self.assertTrue(p['projection']['assumptions'])
        self.assertEqual(ctx['domain'],'synthetic_test')
        self.assertEqual(P.preview_safely(args[0],args[2],args[3],limits=[] )['status'],'INVALID_ANALYSIS_BUDGET')
        self.assertEqual(P.preview_safely(args[0],args[2],args[3],limits={'unsupported':1})['status'],'INVALID_ANALYSIS_BUDGET')
        large=prepare(chain(17));out=P.propose_plans(large[0],large[2],large[3])
        self.assertEqual(out['status'],'BOUNDED_OR_BLOCKED');self.assertFalse(out['original_order_reference']['materialized'])


if __name__=='__main__':unittest.main(verbosity=2)
