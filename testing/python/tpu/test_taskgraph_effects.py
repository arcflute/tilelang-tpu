# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Backend-independent adversarial graph tests. No TVM/runtime imports."""
import importlib.util
from pathlib import Path
import sys
import unittest
from dataclasses import replace

path=Path(__file__).resolve().parents[3]/'tilelang/engine/taskgraph.py'
spec=importlib.util.spec_from_file_location('rv_test_taskgraph',path)
g=importlib.util.module_from_spec(spec);sys.modules[spec.name]=g;spec.loader.exec_module(g)
A,T=g.Access,g.Task

def task(name,access=(),**kwargs):
    return T(name,name,'fixture',tuple(access),**kwargs)

def native(address,lanes=64):
    return {'address':address,'bytes_per_lane':64,'lanes':lanes,'layout':'per_lane','alignment':8,'capacity_per_lane':262144}

class EffectsTests(unittest.TestCase):
    def edges(self,a,b,domain='logical'):
        return [e for e in g.diagnose([a,b])['edges'] if e['domain']==domain]

    def test_overlap_and_disjoint_rectangles(self):
        a=task('a',[A('x',2,region=((0,4),(0,8)))])
        self.assertEqual([e['kind'] for e in self.edges(a,task('b',[A('x',1,region=((2,6),(1,4)))]))],['RAW'])
        self.assertEqual(self.edges(a,task('b',[A('x',1,region=((4,6),(0,8)))])),[])

    def test_alias_different_global_arguments(self):
        es=self.edges(task('a',[A('arg0',2,'GMEM',((0,4),),True)]),task('b',[A('arg1',1,'GMEM',((20,24),),True)]))
        self.assertEqual(es[0]['relation'],'possible_alias')

    def test_unknown_address_space_cannot_prove_disjoint(self):
        es=self.edges(task('a',[A('x',2,'UNKNOWN')]),task('b',[A('y',1,'GMEM')]))
        self.assertEqual(es[0]['relation'],'possible_alias')

    def test_noalias_is_explicit(self):
        self.assertEqual(self.edges(task('a',[A('a',2,'GMEM')]),task('b',[A('b',1,'GMEM')])),[])

    def test_raw_war_waw_independently(self):
        for x,y,want in [(2,1,{'RAW'}),(1,2,{'WAR'}),(2,2,{'WAW'}),(3,3,{'RAW','WAR','WAW'})]:
            self.assertEqual({e['kind'] for e in self.edges(task('a',[A('x',x)]),task('b',[A('x',y)]))},want)

    def test_read_only_sharing(self):
        self.assertEqual(g.diagnose([task('a',[A('x',1)]),task('b',[A('x',1)])])['edges'],[])

    def test_unknown_scratch_blocks_independence(self):
        es=g.diagnose([task('a',unknown=('implicit_scratch_unknown',)),task('b')])['edges']
        self.assertEqual(es[0]['kind'],'UNKNOWN')

    def test_configuration_reuse_unknown_is_not_program_error(self):
        state=(A('state:TR8',3,'configuration'),)
        result=g.diagnose([task('a',states=state),task('b',states=state)])
        self.assertEqual(result['program_legality'],'not_adjudicated')
        self.assertTrue(all(e['status']=='requires_order_or_completion' for e in result['edges']))

    def test_caller_completion_annotation_does_not_discharge_reuse(self):
        state=(A('state:TR8',3,'configuration'),)
        ts=[task('a',states=state),task('sync',completion={'proven':True,'scope':'all','evidence':'fixture explicit completion contract'}),task('b',states=state)]
        es=[e for e in g.diagnose(ts)['edges'] if e['domain']=='configuration']
        self.assertTrue(es and all(e['status']=='requires_order_or_completion' for e in es))

    def test_sync_request_is_not_completion(self):
        ts=[task('a',[A('x',2)]),task('sync',completion={'proven':False,'scope':'all','evidence':'request only'}),task('b',[A('x',1)])]
        self.assertTrue(all(e['status']=='requires_order_or_completion' for e in g.diagnose(ts)['edges']))

    def test_physical_reuse_of_different_logical_storage(self):
        a=task('a',[A('x',2,native=native(0))]);b=task('b',[A('y',1,native=native(0))])
        self.assertFalse(self.edges(a,b))
        self.assertEqual(self.edges(a,b,'physical')[0]['relation'],'possible_per_lane_overlap')
        self.assertFalse(self.edges(a,task('c',[A('z',1,native=native(64))]),'physical'))

    def test_incomparable_native_layout_does_not_flatten(self):
        es=self.edges(task('a',[A('x',2,native=native(0))]),task('b',[A('y',1,native=native(1000,32))]),'physical')
        self.assertEqual(es[0]['relation'],'unknown_native_layout')

    def test_cross_iteration_distance_not_rewritten(self):
        ts=[task('a',[A('x',2)],iteration=(('i',0),)),task('b',[A('x',1)],iteration=(('i',2),))]
        result=g.diagnose(ts)
        self.assertEqual(result['edges'][0]['distance'],(('i',2),))
        result['edges'][0]['distance']=(('i',1),)
        self.assertIn('missing or altered dependency/distance/completion evidence',g.verify_graph(ts,result))

    def test_dynamic_region_is_possible_overlap(self):
        es=self.edges(task('a',[A('x',2,region=None)]),task('b',[A('x',1,region=((100,110),))]))
        self.assertEqual(es[0]['relation'],'possible_overlap')

    def test_unknown_operation_creates_constraint(self):
        self.assertEqual(g.diagnose([task('a',unknown=('unsupported',)),task('b')])['edges'][0]['kind'],'UNKNOWN')

    def test_verifier_rejects_missing_edges_and_bad_effects(self):
        ts=[task('a',[A('x',2)]),task('b',[A('x',1)])];result=g.diagnose(ts);result['edges']=[]
        self.assertTrue(g.verify_graph(ts,result))
        ts=[task('a',[A('x',4)])]
        self.assertIn('invalid access mode',g.verify_graph(ts,g.diagnose(ts)))

    def test_arithmetic_order_retained_without_write_hazard(self):
        es=g.diagnose([task('a',resource='tensor_arithmetic'),task('b',resource='tensor_arithmetic')])['edges']
        self.assertEqual(es[0]['kind'],'numerical_order')

if __name__=='__main__':unittest.main(verbosity=2)
