# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Compiler-independent contract/event negatives; stdlib only, no TVM imports."""
import importlib
import itertools
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
import types
import unittest

ROOT = Path(__file__).resolve().parents[3]
pkg = types.ModuleType('_rv_plan_unit'); pkg.__path__ = [str(ROOT / 'tilelang/engine')]
sys.modules[pkg.__name__] = pkg
G = importlib.import_module(pkg.__name__ + '.taskgraph')
C = importlib.import_module(pkg.__name__ + '.rv_contracts')
L = importlib.import_module(pkg.__name__ + '.rv_lifecycle')
R = importlib.import_module(pkg.__name__ + '.rv_resources')
V = importlib.import_module(pkg.__name__ + '.rv_plan_verify')
A, T = G.Access, G.Task
SCOPE = {'target': 'synthetic:rv-event-tests', 'programming_model': 'rv', 'sdk_id': 'fixture-v1',
         'code_id': 'fixture-code-v1', 'runtime_mode': 'synthetic'}
CTX = {'domain': 'synthetic_test', 'scope': SCOPE}


def native(address=0, **extra):
    n = dict(address=address, bytes_per_lane=64, lanes=64, alignment=32, bank_bytes=16384,
             bank_count=16, layout='per_lane', envelope='exact_full_all_lanes',
             padding='included_in_native_per_lane_envelope', lexical_scope='test_scope')
    n.update(extra)
    return n


def access(name, mode, address=0, region=((0, 4),), **kw):
    return A(name, mode, 'LMEM', region, native=native(address), **kw)


def task(n, accesses=(), state=None, iteration=(), **kw):
    states = kw.pop('states', () if state is None else (A(state, 3, 'configuration'),))
    return T(n, n, 'copy', tuple(accesses), states,
             iteration=iteration, resource='tensor_dma', **kw)


def prepare(tasks, waits=True):
    p = L.program_from_tasks(tasks, SCOPE)
    q = L.original_plan(p, wait_each=waits)
    c = C.synthetic_contract(SCOPE)
    ctx=deepcopy(CTX)
    cap,_=R.original_capacity(p)
    ctx['resources']=R.resource_context(p,capacity=cap or 262144,budget=cap or 262144,reserved=[],synthetic=True,outstanding=32)
    return p, q, c, ctx


def run(args):
    return V.verify_plan(*args).as_dict()


def rules(result):
    return {x['rule'] for x in result['violations'] + result['obligations']}


def reorder(q, names):
    groups = {n: [e for e in q['events'] if e.get('task') == n or
                   (e.get('kind') == 'wait' and e.get('covers') == [n])] for n in names}
    q['events'] = [e for n in names for e in groups[n]] + [
        e for e in q['events'] if e['kind'] == 'wait' and len(e['covers']) > 1]


class PlanTests(unittest.TestCase):
    def assertStatus(self, args, expected, rule=None):
        result = run(args)
        self.assertEqual(result['status'], expected, json.dumps(result, indent=2)[:8000])
        if rule:
            self.assertIn(rule, rules(result))
        return result

    def test_valid_chain_and_independent_implementation(self):
        args = prepare([task('w', [access('x', 2)]), task('r', [access('x', 1)])])
        old_diag, old_prop = G.diagnose, L.proposed_dependencies
        def fail(*_): raise AssertionError('verifier called producer')
        G.diagnose = L.proposed_dependencies = fail
        try:
            result = self.assertStatus(args, 'VALID_UNDER_CONTRACT')
        finally:
            G.diagnose, L.proposed_dependencies = old_diag, old_prop
        self.assertTrue(result['original_order_preserved'])
        self.assertFalse(result['hardware_execution_evidence'])

    def test_negative_metadata_cannot_prove_disjoint(self):
        x, y = access('x', 2), access('y', 1, 32)
        y = replace(y, native=native(32, bytes_per_lane=-64))
        self.assertEqual(G.physical_relation(x, y), 'invalid_native_metadata')
        ts = [task('x', [x]), task('y', [y])]
        self.assertTrue(G.verify_graph(ts, G.diagnose(ts)))
        self.assertStatus(prepare(ts), 'INVALID', 'native_invalid:bytes_per_lane')

    def test_metadata_types_alignment_capacity_and_missing(self):
        cases = [{'bytes_per_lane': 0}, {'bytes_per_lane': True}, {'address': -1},
                 {'address': 1}, {'alignment': 3}, {'lanes': 0}, {'address': '0'},
                 {'capacity_per_lane': 32}, {'bytes_per_lane': 33}]
        for bad in cases:
            with self.subTest(bad=bad):
                a = replace(access('x', 2), native=native(**bad))
                self.assertStatus(prepare([task('a', [a])]), 'INVALID')
        a = replace(access('x', 2), native={'address': 0})
        self.assertStatus(prepare([task('a', [a])]), 'UNKNOWN')
        self.assertStatus(prepare([]), 'VALID_UNDER_CONTRACT')

    def test_unknown_scratch_survives_completion_and_fake_proof(self):
        ts = [task('u', unknown=('unknown_scratch',)),
              task('sync', completion={'proven': True, 'scope': 'all', 'evidence': 'caller text'}), task('v')]
        graph = G.diagnose(ts)
        self.assertTrue(all(e['status'] != 'satisfied_by_original_completion' for e in graph['edges']))
        self.assertStatus(prepare(ts), 'UNKNOWN', 'unknown_semantic_effect')

    def test_raw_war_waw_and_numerical_order(self):
        for modes in [(2, 1), (1, 2), (2, 2)]:
            # External GMEM supplies an initial value for the WAR case.
            ts = [task('a', [A('g', modes[0], 'GMEM', ((0, 4),))]),
                  task('b', [A('g', modes[1], 'GMEM', ((0, 4),))])]
            args = prepare(ts); reorder(args[1], ['b', 'a'])
            self.assertStatus(args, 'INVALID', 'original_semantic_order_violated')
        ts = [task(n, source={'numerical_order_group': 'recurrence'}) for n in ('a', 'b')]
        args = prepare(ts); reorder(args[1], ['b', 'a'])
        self.assertStatus(args, 'INVALID', 'original_semantic_order_violated')

    def test_readonly_shared_and_independent_reorder(self):
        ts = [task(n, [A('g', 1, 'GMEM', ((0, 4),))], state='cfg:' + n) for n in ('a', 'b')]
        args = prepare(ts); self.assertEqual(args[1]['dependencies'], [])
        reorder(args[1], ['b', 'a'])
        self.assertFalse(self.assertStatus(args, 'VALID_UNDER_CONTRACT')['original_order_preserved'])

    def test_finite_permutation_oracle(self):
        # Independent hand oracle: producer A precedes consumer B; C is unrelated.
        ts = [task('a', [access('x', 2)]), task('b', [access('x', 1)]), task('c', [access('y', 2, 128)])]
        valid = 0
        for names in itertools.permutations(('a', 'b', 'c')):
            args = prepare(ts); reorder(args[1], names)
            want = 'VALID_UNDER_CONTRACT' if names.index('a') < names.index('b') else 'INVALID'
            self.assertStatus(args, want); valid += want == 'VALID_UNDER_CONTRACT'
        self.assertEqual(valid, 3)

    def test_region_overlap_and_independent_coordinates(self):
        a = task('a', [A('g', 2, 'GMEM', ((0, 4),))])
        b = task('b', [A('g', 1, 'GMEM', ((4, 8),))])
        args = prepare([a, b]); reorder(args[1], ['b', 'a'])
        self.assertStatus(args, 'VALID_UNDER_CONTRACT')
        b = task('b', [A('g', 1, 'GMEM', ((2, 8),))])
        args = prepare([a, b]); reorder(args[1], ['b', 'a'])
        self.assertStatus(args, 'INVALID')

    def test_possible_alias_and_dynamic_or_unsupported_effects(self):
        args = prepare([task('a', [A('a', 2, 'GMEM', ((0, 4),), True)]),
                        task('b', [A('b', 1, 'GMEM', ((100, 104),), True)])])
        self.assertStatus(args, 'UNKNOWN', 'possible_alias_semantics')
        self.assertStatus(prepare([task('a', [A('a', 1, 'GMEM')])]), 'UNKNOWN', 'dynamic_region')
        self.assertStatus(prepare([task('a', unknown=('unsupported_control',))]), 'UNKNOWN')

    def test_distance_changed_or_edge_deleted(self):
        ts = [task('a', [access('x', 2)], iteration=(('i', 0),)),
              task('b', [access('x', 1)], iteration=(('i', 2),))]
        args = prepare(ts)
        self.assertEqual(args[1]['dependencies'][0]['distance'], [['i', 2]])
        args[1]['dependencies'][0]['distance'][0][1] = 1
        self.assertStatus(args, 'INVALID', 'dependency_distance_changed')
        args = prepare(ts); args[1]['dependencies'] = []
        self.assertStatus(args, 'INVALID', 'required_dependency_missing_or_changed')

    def test_identity_and_missing_duplicate_tasks(self):
        for mutation in ('missing', 'duplicate', 'source', 'binding', 'allocation'):
            args = prepare([task('a', [access('x', 2)])]); q = args[1]
            if mutation == 'missing': q['events'] = []
            if mutation == 'duplicate': q['events'].insert(0, {'kind': 'issue', 'task': 'a'})
            if mutation == 'source': q['task_sources']['a'] = 'wrong'
            if mutation == 'binding': q['bindings']['a'][0] = 'missing'
            if mutation == 'allocation': q['allocations']['duplicate'] = deepcopy(q['allocations']['x/v0'])
            self.assertStatus(args, 'INVALID')
        with self.assertRaises(ValueError):
            L.program_from_tasks([task('a', [access('x', 2)]), task('b', [access('x', 1, 64)])], SCOPE)
        self.assertStatus(prepare([task('a'), task('a')]), 'INVALID')

    def test_undefined_read_and_wrong_version(self):
        self.assertStatus(prepare([task('a', [access('x', 1)])]), 'INVALID', 'read_before_definition')
        args = prepare([task('w', [access('x', 2)]), task('r', [access('x', 1)])])
        args[1]['allocations']['x/v1'] = dict(deepcopy(args[1]['allocations']['x/v0']), version=1)
        args[1]['bindings']['r'] = ['x/v1']
        self.assertStatus(args, 'INVALID', 'wrong_value_or_version')

    def test_source_overwrite_and_pending_output_write(self):
        ts = [task('a', [A('g', 1, 'GMEM', ((0, 4),))]), task('b', [A('g', 2, 'GMEM', ((0, 4),))])]
        self.assertStatus(prepare(ts, False), 'INVALID', 'source_overwrite_before_release')
        ts = [task('a', [A('g', 2, 'GMEM', ((0, 4),))]), task('b', [A('g', 2, 'GMEM', ((0, 4),))])]
        self.assertStatus(prepare(ts, False), 'INVALID', 'target_overwrite_in_flight')

    def test_multiconsumer_release_requires_all(self):
        ts = [task('a', [A('g', 1, 'GMEM', ((0, 4),))]), task('b', [A('g', 1, 'GMEM', ((0, 4),))])]
        args = prepare(ts, False)
        args[1]['events'] += [{'kind': 'wait', 'rule': 'all', 'covers': ['a']},
                             {'kind': 'release', 'allocation': 'g/v0'},
                             {'kind': 'wait', 'rule': 'all', 'covers': ['b']}]
        self.assertStatus(args, 'INVALID', 'release_with_active_consumer')
        args[1]['events'][2]['covers'] = ['a', 'b']
        self.assertStatus(args, 'VALID_UNDER_CONTRACT')

    def test_wait_scope_future_task_and_visibility(self):
        args = prepare([task('a', [A('g', 2, 'GMEM', ((0, 4),))])])
        args[2]['waits']['all']['classes'] = ['tensor_arithmetic']
        self.assertStatus(args, 'INVALID', 'wait_instruction_class_mismatch')
        args = prepare([task('a')]); args[1]['events'].insert(0, {'kind': 'wait', 'rule': 'all', 'covers': ['a']})
        self.assertStatus(args, 'INVALID', 'wait_does_not_cover_prior_issue')
        args = prepare([task('a', [A('g', 2, 'GMEM', ((0, 4),))])])
        args[2]['waits']['all']['facts']['target_visible_to'] = C.fact(['device'], 'SYNTHETIC', ['test'])
        self.assertStatus(args, 'INVALID', 'final_output_not_visible')

    def test_configuration_capture_is_not_operation_completion(self):
        ts = [task('a', state='TR8'), task('b', state='TR8')]
        args = prepare(ts, False)
        args[1]['events'].append({'kind': 'wait', 'rule': 'all', 'covers': ['a', 'b']})
        self.assertStatus(args, 'INVALID', 'configuration_overwritten_in_flight')
        args[2]['facts']['configuration_capture_at_issue'] = C.fact(True, 'SYNTHETIC', ['test'])
        self.assertStatus(args, 'VALID_UNDER_CONTRACT')
        args[1]['events'].pop()
        self.assertStatus(args, 'INVALID', 'completion_not_established')
        args = prepare(ts)
        args[2]['waits']['all']['facts']['configuration_reusable'] = C.fact(False, 'SYNTHETIC', ['test'])
        self.assertStatus(args, 'INVALID', 'configuration_overwritten_in_flight')

    def test_configure_before_issue_can_be_clobbered(self):
        args = prepare([task('a', state='TR8'), task('b', state='TR8')])
        args[1]['events'] = [{'kind': 'configure', 'task': 'a'}, {'kind': 'configure', 'task': 'b'},
                             {'kind': 'issue', 'task': 'a'}, {'kind': 'issue', 'task': 'b'},
                             {'kind': 'wait', 'rule': 'all', 'covers': ['a', 'b']}]
        self.assertStatus(args, 'INVALID', 'configuration_definition_lost')

    def test_physical_reuse_not_separate_storage(self):
        ts = [task('a', [access('x', 2, 0, ((0, 4),))]), task('b', [access('y', 2, 0, ((100, 104),))])]
        args = prepare(ts, False)
        self.assertEqual(args[1]['dependencies'], [])
        self.assertStatus(args, 'INVALID', 'target_overwrite_in_flight')
        args = prepare(ts + [task('r', [access('x', 1)])])
        self.assertStatus(args, 'INVALID', 'wrong_value_or_version')
        args = prepare(ts)
        self.assertStatus(args, 'VALID_UNDER_CONTRACT')

    def test_contract_mismatch_and_synthetic_on_real(self):
        for key in ('sdk_id', 'target', 'code_id', 'runtime_mode'):
            args = prepare([task('a')]); args[2]['scope'][key] = 'wrong'
            self.assertStatus(args, 'INVALID', 'target_sdk_code_or_mode_mismatch')
        args = prepare([task('a')]); args[3]['domain'] = 'real'
        self.assertStatus(args, 'INVALID', 'synthetic_contract_on_real_target')
        args = list(prepare([task('a')])); args[2] = C.unknown_contract(SCOPE); args[3]['domain'] = 'real'; args[3].pop('resources')
        self.assertStatus(args, 'UNKNOWN')

    def test_invalid_dominates_unknown(self):
        args = prepare([task('a', [access('x', 2)], unknown=('scratch',)), task('b', [access('x', 1)])])
        reorder(args[1], ['b', 'a'])
        r = self.assertStatus(args, 'INVALID', 'original_semantic_order_violated')
        self.assertTrue(r['obligations'])

    def test_snapshot_mutation_invalidates_result(self):
        args = prepare([task('a', [access('x', 2)])])
        result = V.verify_plan(*args)
        self.assertTrue(result.is_current(*args))
        for i in range(4):
            modified = deepcopy(args); modified[i]['mutation'] = True
            self.assertFalse(result.is_current(*modified))
        output = result.as_dict(); output['status'] = 'NOT_A_CERTIFICATE'
        self.assertEqual(result.as_dict()['status'], 'VALID_UNDER_CONTRACT')

    def test_real_completion_annotation_not_admitted(self):
        args = prepare([task('a', state='TR8'), task('b', state='TR8')])
        p, q, _, ctx = args
        scope = dict(SCOPE, target='tpu -mcpu=bm1690e', runtime_mode='pcie', sdk_id=None)
        p['scope'] = scope; q['program_digest'] = C.digest(p)
        c = C.unknown_contract(scope, ['copy']); ctx = {'domain': 'real', 'scope': scope}
        c['waits']['all']['facts']['configuration_reusable'] = C.fact(True, 'EVIDENCE_SUPPORTED', ['caller string'])
        self.assertStatus((p, q, c, ctx), 'UNKNOWN', 'configuration_overwritten_in_flight')

    def test_conditional_effects_not_silently_serial(self):
        a = task('a', [access('x', 2)], source={'execution_condition':'UNKNOWN'})
        b = task('b', [access('x', 1)])
        args = prepare([a,b]); reorder(args[1], ['b','a'])
        self.assertStatus(args, 'UNKNOWN', 'conditional_semantic_order')

    def test_abi_output_version_and_geometry_cannot_change(self):
        args = prepare([task('w', [A('g',2,'GMEM',((0,4),))])])
        args[1]['allocations']['g/v0']['version'] = 1
        self.assertStatus(args, 'INVALID', 'external_interface_version_changed')
        args = prepare([task('w', [access('x',2)])])
        args[1]['allocations']['x/v0']['native']['bytes_per_lane'] = 32
        self.assertStatus(args, 'INVALID', 'native_geometry_changed')
        args = prepare([task('w', [access('x',2)])])
        args[1]['allocations']['x/v0']['native']['capacity_per_lane'] = 1024*1024
        self.assertStatus(args, 'INVALID', 'native_capacity_exceeds_bank_geometry')

    def test_native_identity_conflict_and_unknown_layout(self):
        x = replace(access('x',2), native=native(0, allocation='one-native-id'))
        y = replace(access('y',2,64), native=native(64, allocation='one-native-id'))
        self.assertStatus(prepare([task('x',[x]),task('y',[y])]), 'INVALID', 'conflicting_native_allocation_identity')
        x = replace(x, native=native(0,layout='uninterpreted'))
        self.assertStatus(prepare([task('x',[x])]), 'UNKNOWN', 'native_layout_not_supported')

    def test_configuration_read_uses_original_definition(self):
        a = task('a',state='TR8')
        b = task('b',states=(A('TR8',1,'configuration'),))
        c = task('c',state='TR8')
        args = prepare([a,b,c]); reorder(args[1],['a','c','b'])
        self.assertStatus(args, 'INVALID', 'wrong_configuration_version')

    def test_completion_does_not_imply_source_release_or_visibility(self):
        args = prepare([task('a',[A('g',1,'GMEM',((0,4),))]),task('b',[A('g',2,'GMEM',((0,4),))])])
        args[2]['waits']['all']['facts']['source_reusable'] = C.fact(False,'SYNTHETIC',['test'])
        self.assertStatus(args,'INVALID','source_overwrite_before_release')
        args = prepare([task('a',[access('x',2)]),task('b',[access('x',1)])])
        args[2]['waits']['all']['facts']['target_visible_to'] = C.fact(['host'],'SYNTHETIC',['test'])
        self.assertStatus(args,'INVALID','read_before_target_visible')

    def test_overwritten_old_value_needs_no_visibility(self):
        ts=[task('a',[access('x',2)]),task('b',[access('x',2)]),task('c',[access('x',1)])]
        args=prepare(ts)
        args[2]['waits']['done_only']=deepcopy(args[2]['waits']['all'])
        args[2]['waits']['done_only']['facts']['target_visible_to']=C.fact([],'SYNTHETIC',['test'])
        args[1]['events'][1]['rule']='done_only'
        self.assertStatus(args,'VALID_UNDER_CONTRACT')

    def test_valid_explicit_local_version_binding(self):
        ts=[task('w',[access('x',2)]),task('r',[access('x',1)])]
        args=prepare(ts)
        args[1]['allocations']['x/v1']=dict(deepcopy(args[1]['allocations']['x/v0']),version=1)
        args[1]['allocations']['x/v1']['native']['address']=128
        for n in ('w','r'):args[1]['bindings'][n]=['x/v1']
        self.assertStatus(args,'VALID_UNDER_CONTRACT')

    def test_malformed_contract_values_and_program_do_not_crash(self):
        for mutation in ([],None,{'schema':1}):
            args=list(prepare([task('a')]))
            args[2]=mutation
            self.assertStatus(args,'INVALID')
        args=prepare([task('a')]);args[2]['facts']['asynchronous']['value']=1
        self.assertStatus(args,'INVALID','invalid_fact_value:asynchronous')
        args=list(prepare([]));args[0]=[]
        self.assertStatus(args,'INVALID')

    def test_released_version_not_reused_and_bounded_analysis(self):
        args=prepare([task('w',[access('x',2)]),task('r',[access('x',1)])])
        args[1]['events'].insert(2,{'kind':'release','allocation':'x/v0'})
        self.assertStatus(args,'INVALID','use_after_release')
        args=prepare([task(str(i)) for i in range(129)])
        self.assertStatus(args,'UNKNOWN','finite_plan_budget')

    def test_in_place_values_and_task_id_namespace(self):
        args=prepare([task('external:x',[access('x',2)]), task('inplace',[access('x',3)])])
        self.assertStatus(args,'VALID_UNDER_CONTRACT')
        values=args[0]['logical_values']
        self.assertEqual(values[0]['consumers'],[{'task':'inplace','access':0}])
        self.assertEqual(values[1]['consumers'],[])

    def test_instruction_class_is_bound_and_not_physical_engine(self):
        args=prepare([replace(task('a'),resource='tensor_arithmetic')])
        self.assertStatus(args,'INVALID','operation_instruction_class_mismatch')
        args=prepare([task('a')])
        self.assertIsNone(args[2]['facts']['physical_resource_mapping']['value'])
        self.assertStatus(args,'VALID_UNDER_CONTRACT')

    def test_incomparable_bank_geometry_is_not_disjoint(self):
        x=access('x',2,0)
        y=replace(access('y',2,128),native=native(128,bank_bytes=8192,bank_count=32))
        self.assertEqual(G.physical_relation(x,y),'unknown_native_layout')
        self.assertStatus(prepare([task('x',[x]),task('y',[y])]),'UNKNOWN','physical_value_preservation')


if __name__ == '__main__':
    unittest.main(verbosity=2)
