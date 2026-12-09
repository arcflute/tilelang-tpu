# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Finite store-configuration proposals, not executable lowering.

Only configure(store_i) crosses the immediately preceding load_i wait. The
reviewed model basis is partial: auxiliary wait noninterference is not admitted.
No native emitter is invoked until a future independently reviewed rule closes
that obligation. M8, M9 and M10 rules retain their original meanings.
"""
from copy import deepcopy
from .rv_contracts import digest
from .rv_copy_contracts import valid_issue_provider, ISSUE_CONDITIONS
from .rv_loop_lowering import copy_loop_geometry

RULE = 'rv-copy-config-hoist-analysis-v1'
FACTS = ('configure_has_no_submission', 'configure_has_no_extra_effect',
         'primary_wait_configuration_disjoint', 'auxiliary_wait_configuration_disjoint',
         'configuration_ownership_stable', 'automatic_dependency_inputs_preserved')

# Diagnostic relationships, not a provider or additional entry assumptions.
# A thread-local pointer does not establish ownership of its reachable objects;
# a copied command can still name shared mutable data. Keep private extraction
# details outside the repository and retain the original partial facts below.
OPEN_MODEL_RELATIONS = {
    'auxiliary_wait_configuration_disjoint': {
        'objects': ['caller_configuration', 'queued_command', 'engine_state', 'model_memory'],
        'missing_relation': 'transitive auxiliary access footprint and indirect target binding',
        'insufficient_evidence': 'encoded command copy alone does not prove all reachable objects disjoint'},
    'configuration_ownership_stable': {
        'objects': ['thread_local_pointer', 'configuration_pointee', 'thread_context'],
        'missing_relation': 'pointee ownership from creation through reentry and destruction',
        'insufficient_evidence': 'thread-local storage or a caller assertion of fresh entry is not an ownership proof'},
    'automatic_dependency_inputs_preserved': {
        'objects': ['configuration_pointee', 'address_history', 'issue_counters', 'engine_completion'],
        'missing_relation': 'all writers and aliases of dependency state across the exchanged wait',
        'insufficient_evidence': 'unchanged issue order and integer ID helpers do not establish state equality'},
}


def commutation_basis(program, contract, context):
    """Separate access/ownership claims; caller labels cannot admit real facts."""
    if contract['kind'] == 'synthetic':
        if context.get('domain') != 'synthetic_test' or program['scope'] != contract['scope']:
            raise ValueError('synthetic commutation scope mismatch')
        model = context.get('synthetic_config_wait', {})
        facts = {key: model.get(key) for key in FACTS}
        if any(v is not None and type(v) is not bool for v in facts.values()):
            raise ValueError('synthetic facts must be bool or unknown')
        kind = 'SYNTHETIC'
    else:
        copy_loop_geometry(program)
        if (not valid_issue_provider(contract, context) or
                contract['provider']['program_digest'] != digest(program) or
                context.get('model_execution_conditions') != ISSUE_CONDITIONS):
            raise ValueError('unreviewed Copy model identity/conditions')
        # Direct TR/GR writes and primary counter wait are disjoint. The
        # global wait also covers auxiliary engines and joins their threads.
        # The current Copy basis does not close their configuration access
        # footprint/ownership. Do not add an "empty auxiliary engine" premise.
        facts = dict(configure_has_no_submission=True, configure_has_no_extra_effect=True,
                     primary_wait_configuration_disjoint=True,
                     auxiliary_wait_configuration_disjoint=None,
                     configuration_ownership_stable=None,
                     # Issue order is unchanged, but that alone does not close
                     # auxiliary access to associated dependency metadata.
                     automatic_dependency_inputs_preserved=None)
        kind = 'REVIEWED_PARTIAL_MODEL'
    return {'version': RULE, 'kind': kind, 'facts': facts,
            'program': digest(program), 'contract': digest(contract),
            'context': digest(context), 'analysis_only': True,
            'observables': ['tensor_values', 'configuration_definitions', 'command_state',
                            'pending_engine_uses', 'normal_return', 'host_obligations'],
            'excluded': ['allocator_statistics', 'arbitrary_failure_equivalence',
                         'interposition', 'external_concurrent_mutation', 'board'],
            'remaining_scope': 'Copy-only does not itself prove auxiliary counters/threads idle',
            'ownership_diagnostics_version': 'rv-copy-config-ownership-notes-v1',
            'unresolved_relations': (deepcopy(OPEN_MODEL_RELATIONS)
                                     if kind == 'REVIEWED_PARTIAL_MODEL' else {}),
            'execution_allowed': False}


def propose_config_hoist(program, control):
    """Mechanical event edit only; never used as a legality predicate."""
    q = deepcopy(control)
    tasks = program['tasks']
    if not 2 <= len(tasks) <= 16 or len(tasks) % 2:
        raise ValueError('one to eight pairs required')
    events = q['events']
    if len(events) != len(tasks) * 3 + 1:
        raise ValueError('complete-wait control required')
    for i in range(len(tasks) // 2):
        j = i * 6
        if (events[j+2].get('kind') != 'wait' or
                events[j+3] != {'kind': 'configure', 'task': tasks[2*i+1]['name']}):
            raise ValueError('expected load wait and store configuration')
        events[j+2], events[j+3] = events[j+3], events[j+2]
    return q


def preview_safely(analysis, source, original, addressed, target, producer, builds):
    """Real IR/C0 inspection; no candidate lowering under incomplete basis."""
    try:
        from .rv_loop_lowering import preview_loop_safely
        from .rv_wait_constraints import analysis_context
        from .rv_copy_contracts import copy_issue_contract
        from .rv_evidence import collect_evidence
        from .rv_config_hoist_check import check_config_hoist
        control = preview_loop_safely(analysis, source, original, addressed, target, producer, builds)
        if control['status'] != 'BOUND_MODEL_LOOP_TEXT':
            raise ValueError('supported M8 complete-wait control unavailable: ' + str(control.get('diagnostics')))
        p, b, ctx = control['program'], control['plan'], deepcopy(control['context'])
        ctx['model_execution_conditions'] = deepcopy(ISSUE_CONDITIONS)
        c = copy_issue_contract(p, ctx, builds)
        ref = control['reference']
        ctx = analysis_context(p, b, ctx, ref)
        ev = collect_evidence(p, c, ctx, code=ref).as_dict()
        basis = commutation_basis(p, c, ctx)
        q = propose_config_hoist(p, b)
        proof = check_config_hoist(p, b, q, c, ctx, ref, ev, basis, control).as_dict()
        # This version deliberately has no native/apply/experiment route.
        return {'status': 'CONFIG_HOIST_ANALYSIS', 'rule': RULE, 'analysis_only': True,
                'program': p, 'control': control, 'plan': q, 'contract': c,
                'context': ctx, 'reference': ref, 'evidence': ev, 'basis': basis,
                'proof': proof, 'candidate_source': None, 'emitter_called': False,
                'lowering_status': 'BLOCKED_COMMUTATION', 'execution_allowed': False,
                'hardware_allowed': False, 'automatic_application_allowed': False,
                'original_C_fallback': True}
    except Exception as exc:
        return {'status': 'config_hoist_unavailable', 'diagnostics': [type(exc).__name__+': '+str(exc)],
                'analysis_only': True, 'execution_allowed': False, 'candidate_source': None,
                'emitter_called': False, 'original_C_fallback': True}
