# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Pure comparison scope and budget regressions; no compiler/SDK loads."""
from test_rv_plan_verify import C
from copy import deepcopy
import importlib
import json
import unittest

E = importlib.import_module('_rv_plan_unit.rv_model_experiment')
B = importlib.import_module('_rv_plan_unit.rv_model_binding')
M = importlib.import_module('_rv_plan_unit.rv_model_contracts')


class ComparisonTests(unittest.TestCase):
    def test_finite_comparison_budget_is_independent_and_immutable(self):
        rows = [{'run_id': f'{role}_{n}', 'role': role, 'N': n, 'width': 32}
                for n in (1, 2, 5, 8) for role in ('C0', 'C1')]
        b = E.wait_comparison_budget('test', rows, entries=8, kernels=8, units=56)
        rows[0]['role'] = 'R'
        self.assertEqual(b.as_dict()['matrix'][0]['role'], 'C0')
        for key, value in [('entries', 9), ('kernels', 9), ('units', 57),
                           ('units', 55), ('entries', True), ('kernels', -1)]:
            kw = dict(entries=8, kernels=8, units=56); kw[key] = value
            with self.assertRaises(ValueError):
                E.wait_comparison_budget('test', b.as_dict()['matrix'], **kw)
        for matrix in (rows, [], None, [None]):
            with self.assertRaises(ValueError):
                E.wait_comparison_budget('test', matrix, entries=8, kernels=8, units=56)

    def test_old_R_C_permission_cannot_be_reused(self):
        rows = [{'run_id': 'C0', 'role': 'C0'}]
        b = E.wait_comparison_budget('test', rows, entries=1, kernels=1, units=7)
        req = {'domain': 'isolated_cmodel', 'hardware_allowed': False}
        payload = json.dumps({'request_digest': C.digest(req), 'batch_digest': C.digest(b.as_dict())})
        with self.assertRaises(PermissionError):
            E.require_current_wait_permission(E.ModelCasePermit(payload), req, b)
        p = E.WaitComparisonPermit(payload)
        E.require_current_wait_permission(p, req, b)
        for key, value in [('domain', 'pcie'), ('hardware_allowed', True)]:
            changed = dict(req); changed[key] = value
            with self.assertRaises(PermissionError): E.require_current_wait_permission(p, changed, b)

    def test_persisted_budget_preserves_authorization_content(self):
        b = E.wait_comparison_budget('roundtrip', [{'run_id': 'C0', 'role': 'C0'}],
                                     entries=1, kernels=1, units=7)
        stored = E.WaitComparisonBudget(json.dumps(b.as_dict(), indent=2))
        req = {'case': stored.as_dict()['matrix'][0], 'budget': {
            'batch_digest': C.digest(stored.as_dict()), 'entry_rule': E.ENTRY_RULE,
            'reserved_entries': 0, 'reserved_kernels': 0, 'reserved_units': 0}}
        # Deliberately missing model build identity: persistence itself must
        # pass, then the next independent admission gate must reject it.
        with self.assertRaisesRegex(PermissionError, 'unreviewed model build identity'):
            E.authorize_wait_comparison(req, batch=stored, inspected={}, inspection_args=())

    def test_relative_semantics_does_not_upgrade_whole_kernel(self):
        scope = {'target': 'tpu -mcpu=bm1690e', 'programming_model': 'rv',
                 'runtime_mode': 'cmodel', 'sdk_id': 'reviewed-model-builds-sha256:' + C.digest(B.REVIEWED_BUILDS),
                 'code_id': 'exact'}
        contract = M._contract(scope, 'exact-program', B.REVIEWED_BUILDS)
        ctx = {'domain': 'real', 'scope': scope, 'model_execution_conditions': dict(M.CONDITIONS)}
        s = M.repeated_wait_semantics(contract, ctx)
        self.assertIn('runtime_failure_equivalence', s['excluded'])
        self.assertIn('allocator_call_statistics', s['excluded'])
        self.assertEqual(s['wait_effects']['engine_thread'], 'joined_by_first_successful_wait')
        self.assertIsNone(C.known(contract['facts']['effects_complete'], contract))
        self.assertFalse(s['execution_allowed'])
        for key, value in [('FORBID_CMD_EXECUTE', '1'), ('DUMP_CMD', '0')]:
            bad = deepcopy(ctx); bad['model_execution_conditions'][key] = value
            with self.assertRaises(ValueError): M.repeated_wait_semantics(contract, bad)
        bad = deepcopy(contract); bad['scope']['runtime_mode'] = 'pcie'
        with self.assertRaises(ValueError): M.repeated_wait_semantics(bad, ctx)


if __name__ == '__main__': unittest.main()
