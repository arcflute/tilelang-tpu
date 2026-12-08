# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Reviewed, partial Copy completion facts for one atomic model build.

These are conditional implementation deductions, not ISA/board guarantees.
No library loads occur here. The experiment runner must independently establish
the conditions. Opaque identities and public symbol locators are not SDK text.
Unknown effects, host visibility, capture-at-issue and hardware resources remain
unknown. The provider cannot be extended with caller-supplied facts.
"""
from copy import deepcopy
from .rv_contracts import digest, fact, unknown_contract
from .rv_model_binding import check_builds, _rv_target

PROVIDER = 'atomic-model-copy-completion-v1'
CONDITIONS = (('FORBID_CMD_EXECUTE', '0'), ('DUMP_CMD', None),
              ('single_kernel_core', True), ('copy_only', True),
              ('no_external_configuration_writer', True))


def _contract(scope, program_digest, builds):
    check_builds(builds)
    if (scope.get('runtime_mode') != 'cmodel' or scope.get('programming_model') != 'rv'
            or not _rv_target(scope.get('target')) or
            scope.get('sdk_id') != 'reviewed-model-builds-sha256:' + digest(builds)):
        raise ValueError('model completion provider scope mismatch')
    c = unknown_contract(scope, ['tl.tpu.copy'])
    c.update(id=PROVIDER, provider={'version': PROVIDER, 'builds': deepcopy(builds),
             'program_digest': program_digest, 'conditions': dict(CONDITIONS)})
    def supported(value, chain):
        return fact(value, 'EVIDENCE_SUPPORTED', [PROVIDER + ':' + chain])
    c['instruction_classes']['tl.tpu.copy'] = supported('tensor_dma', 'rvt_dma_ld/rvt_dma_st')
    c['facts']['asynchronous'] = supported(True, 'issue_desc/cmodel_engine_thread_fnc')
    c['facts']['issue_order'] = supported('submission_only', 'issue_desc')
    w = c['waits']['all']
    w.update(coverage='all_prior_tasks', classes=['tensor_dma'])
    # global_dma returns before atomic_global_dma publishes the completion ID;
    # set_engine_id and wait_engine_done use the same mutex/counter. DUMP_CMD
    # must be absent: that branch skips data movement but advances the counter.
    for name in ('execution_complete', 'source_reusable', 'target_reusable'):
        w['facts'][name] = supported(True, 'global_dma/atomic_global_dma/set_engine_id/wait_engine_done')
    w['facts']['target_visible_to'] = supported(['device'], 'same-model-memory/completion-mutex')
    w['facts']['configuration_reusable'] = supported(True, 'rvt_dma_ld/rvt_dma_st/issue_desc/copied-command/completion')
    return c


def model_copy_contract(program, context, builds):
    from .rv_loop_lowering import copy_loop_geometry
    copy_loop_geometry(program)
    if context.get('model_execution_conditions') != dict(CONDITIONS):
        raise ValueError('model execution conditions not independently specified')
    return _contract(program['scope'], digest(program), builds)


def valid_provider(contract, context=None):
    try:
        p = contract['provider']
        if digest(contract) != digest(_contract(contract['scope'], p['program_digest'], p['builds'])):
            return False
        return context is None or (context.get('domain') == 'real' and
            context.get('model_execution_conditions') == dict(CONDITIONS) and
            context.get('scope') == contract['scope'])
    except (ValueError, KeyError, TypeError):
        return False


def admitted_value(f, contract):
    if not valid_provider(contract):
        return None
    # Match an exact reviewed field, not an arbitrary EVIDENCE_SUPPORTED label.
    values = list(contract['facts'].values()) + list(contract['instruction_classes'].values())
    values += list(contract['waits']['all']['facts'].values())
    if any(f == x and x['status'] == 'EVIDENCE_SUPPORTED' for x in values):
        return deepcopy(f['value'])
    return None
