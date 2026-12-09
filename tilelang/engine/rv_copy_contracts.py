# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Partial, model-only Copy issue observations. No SDK or runtime imports.

This separate provider does not widen the serial completion provider. It admits
read completion of the *represented TR/GR fields* at a successful issue return,
not source release, command completion, all CSR capture, queue credit, or host
visibility. Unknown command-storer/dependency effects remain independent gaps.
"""
from copy import deepcopy
import re
from .rv_contracts import digest, fact
from .rv_model_contracts import CONDITIONS, _contract

PROVIDER = 'atomic-model-copy-issue-fields-v1'
ISSUE_CONDITIONS = dict(CONDITIONS, initialized_open_model=True,
                        no_external_command_submitter=True,
                        normal_return_without_interposition=True)


def copy_subset(program):
    """Finite noalias complete local tiles; NOT a general Copy effects proof."""
    tasks = program['tasks']
    if not 2 <= len(tasks) <= 16:
        raise ValueError('two to sixteen Copy instances required')
    states = set()
    global_reads, global_writes = set(), set()
    for t in tasks:
        a = t['accesses']; meta = t['source']['operand_origins']
        if (t['operation'] != 'tl.tpu.copy' or t['resource'] != 'tensor_dma' or
                t['source'].get('execution_condition') != 'finite_unconditional' or
                len(a) != 2 or len(meta) != 2 or [x['mode'] for x in a] != [1, 2] or
                [x['space'] for x in a] not in (['GMEM', 'LMEM'], ['LMEM', 'GMEM'])):
            raise ValueError('only finite load/store Copy effects supported')
        if len(t['iteration']) > 1 or any(type(i) is not int or not 0 <= i < 8 for _, i in t['iteration']):
            raise ValueError('finite iteration bound or identity')
        extents = []
        for x, m in zip(a, meta):
            shape, region = m['logical_shape'], x['region']
            if (m['dtype'] != 'float16' or x['may_alias'] or len(shape) != 2 or
                    any(type(v) is not int or v <= 0 for v in shape) or
                    not isinstance(region, (list, tuple)) or len(region) != 2 or
                    any(len(r) != 2 or any(type(v) is not int for v in r) or
                        not 0 <= r[0] < r[1] <= size for r, size in zip(region, shape))):
                raise ValueError('noalias static FP16 regions required')
            if x['space'] == 'LMEM' and list(map(list, region)) != [[0, v] for v in shape]:
                raise ValueError('complete local tile required')
            if list(region[0]) != [0, shape[0]] or shape[1] % (region[1][1]-region[1][0]):
                raise ValueError('full rows and integral static tiles required')
            if x['space'] == 'GMEM':
                (global_reads if x['mode'] == 1 else global_writes).add(x['storage'])
            extents.append([hi-lo for lo, hi in region])
        if extents[0] != extents[1]:
            raise ValueError('Copy shape mismatch')
        descriptors = t['source'].get('descriptors', [])
        ids = [s['storage'] for s in t['states']]
        if (len(ids) != 2 or len(set(ids)) != 2 or
                set(ids) != {'state:' + d['register'] for d in descriptors} or
                any(d.get('layout') != 'FREE_LAYOUT' for d in descriptors) or
                any(s['mode'] != 3 or s['space'] != 'configuration' for s in t['states'])):
            raise ValueError('original TR/GR observations required')
        if (sum(bool(re.fullmatch(r'state:TR(?:[89]|[12][0-9]|3[01])', s)) for s in ids) != 1 or
                sum(bool(re.fullmatch(r'state:GR3[2-9]', s)) for s in ids) != 1):
            raise ValueError('only observed TR/GR fields supported')
        states.update(ids)
    if global_reads & global_writes:
        raise ValueError('input/output alias outside the analysis subset')
    return sorted(states)


def _issue_contract(scope, program_digest, builds, states):
    c = _contract(scope, program_digest, builds)
    c['id'] = PROVIDER
    c['analysis_only'] = True
    c['provider'].update(version=PROVIDER, conditions=deepcopy(ISSUE_CONDITIONS),
                         configuration_states=sorted(states))
    c['facts']['configuration_read_complete_on_issue_return'] = fact(
        sorted(states), 'EVIDENCE_SUPPORTED',
        [PROVIDER + ':rvt_dma_ld/rvt_dma_st/issue_desc/send_command_to_fifo/encoded-descriptor'])
    # Preserve UNKNOWN for capture-at-issue, full effects, physical engines,
    # resources and host visibility. The above is successful-return, not issue.
    return c


def copy_issue_contract(program, context, builds):
    states = copy_subset(program)
    if context.get('model_execution_conditions') != ISSUE_CONDITIONS:
        raise ValueError('Copy issue conditions must come from analysis context')
    return _issue_contract(program['scope'], digest(program), builds, states)


def valid_issue_provider(contract, context=None):
    try:
        p = contract['provider']
        canonical = _issue_contract(contract['scope'], p['program_digest'], p['builds'], p['configuration_states'])
        return (digest(canonical) == digest(contract) and (context is None or
                (context.get('domain') == 'real' and context.get('scope') == contract['scope'] and
                 context.get('model_execution_conditions') == ISSUE_CONDITIONS)))
    except (ValueError, TypeError, KeyError):
        return False
