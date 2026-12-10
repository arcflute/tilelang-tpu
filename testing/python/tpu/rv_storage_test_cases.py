# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Saved-input semantic mutations. No TVM, SDK, or generated verdict trust."""
from copy import deepcopy
from unittest.mock import patch
import importlib


def run_cases(S, bundles):
    results = []

    def arguments(case='copy_n2', candidate=1, real=False):
        g, x = bundles[case]
        p, c, ctx = (g[k] for k in ('lifecycle', 'capability_contract', 'verification_context')) if real else (
            x['projected'][k] for k in ('program', 'contract', 'context'))
        rows = g['mapping_preview']['candidate_mappings'] if real else x['candidate_mappings']
        preview = g['plan_preview'] if real else x['preview']
        return deepcopy([p, preview['candidates'][candidate]['plan'], c, ctx,
                         g['allocation_use_index'], g['lifecycle'],
                         rows['candidates'][candidate]['storage_requirements']])

    def reject(label, args, change, *, rebound=True, rule=None):
        change(args)
        if rebound:
            args[-1]['inputs'] = [S.digest(x) for x in args[:-1]]
        out = S.check_storage_requirements(*args)
        assert out['status'] == 'INVALID', (label, out)
        if rule:
            assert rule in str(out['violations']) + str(out['candidate_plan_violations']), (label, out)
        results.append({'case': label, 'identity_refreshed': rebound, 'check': out})

    a = arguments()
    before = deepcopy(a)
    assert S.check_storage_requirements(*a) == S.check_storage_requirements(*a)
    assert a == before
    # Explicitly break both producer entry points while checking saved requests.
    P = importlib.import_module(S.__package__ + '.rv_plan_proposals')
    with patch.object(S, 'describe_storage_requirements', side_effect=AssertionError('producer called')), \
            patch.object(P, '_flow', side_effect=AssertionError('producer flow called')):
        assert S.check_storage_requirements(*a)['structural_status'] == 'MATCHED_REQUIREMENTS'
    results.append({'case': 'independent_pure_repeatable_checker', 'status': 'PASS'})

    def wrong_consumer(a):
        a[-1]['values'][0]['consumers'], a[-1]['values'][1]['consumers'] = (
            a[-1]['values'][1]['consumers'], a[-1]['values'][0]['consumers'])
    reject('second_iteration_reads_first_value', arguments(), wrong_consumer,
           rule='value_consumers_missing_or_wrong')
    reject('missing_fanout_consumer', arguments('fanout'),
           lambda a: a[-1]['values'][0]['consumers'].pop(), rule='value_consumers_missing_or_wrong')
    reject('missing_definition', arguments(), lambda a: a[-1]['values'].pop(), rule='value_definition_coverage')
    reject('missing_operand', arguments(), lambda a: a[-1]['uses'].pop(), rule='used_operand_coverage')
    reject('duplicate_consumer', arguments('fanout'),
           lambda a: a[-1]['values'][0]['consumers'].append(a[-1]['values'][0]['consumers'][0]),
           rule='value_consumers_missing_or_wrong')
    reject('fanout_lifetime_ends_at_first_consumer', arguments('fanout'),
           lambda a: a[-1]['values'][0]['logical_retention'].update(through_consumer_issue=0),
           rule='value_retention_truncated')
    reject('logical_live_overlap_omitted', arguments(),
           lambda a: a[-1].update(simultaneous_values=[]), rule='simultaneous_retention_omitted')
    reject('merge_overlapping_slots', arguments(),
           lambda a: a[-1]['uses'][1].update(slot=a[-1]['uses'][0]['slot']), rule='slot_owner_or_geometry')
    reject('unused_entry_becomes_slot', arguments(),
           lambda a: a[-1]['slots'].append({**deepcopy(a[-1]['slots'][0]), 'id': 'unused', 'use_ids': []}),
           rule='unused_or_invented_slot')
    reject('unused_entry_omitted', arguments(), lambda a: a[-1]['unused_local_entries'].clear(),
           rule='unused_allocation_coverage')
    reject('borrow_other_family', arguments('two_live_local'),
           lambda a: a[-1]['slots'][0].update(input_family=a[-1]['slots'][1]['input_family']),
           rule='slot_owner_or_geometry')
    reject('input_scope_used_as_lowered_scope', arguments(),
           lambda a: a[-1]['slots'][0]['allocation_templates'].update(
               after_address=deepcopy(a[-1]['slots'][0]['allocation_templates']['input'])),
           rule='lexical_stage_or_template_changed')
    reject('cross_iteration_scope_missing', arguments(),
           lambda a: a[-1]['values'][0].update(crossed_lowered_loops=[]), rule='cross_iteration_scope_omitted')
    reject('native_envelope_claimed_exact', arguments(),
           lambda a: a[-1]['slots'][0]['observed_native'][0].update(envelope='exact'),
           rule='native_evidence_replaced')
    reject('allocation_exists_flag', arguments(),
           lambda a: a[-1]['slots'][1].update(allocation_exists=True), rule='unrecognized_storage_slot_field')
    reject('manual_PROVED', arguments(), lambda a: a[-1].update(status='PROVED'), rule='storage_materialization_claim')
    reject('caller_execution_flag', arguments(), lambda a: a[-1].update(execution_allowed=True), rule='storage_request_cannot_apply')
    reject('unimplemented_slot_called_existing', arguments(),
           lambda a: a[-1]['slots'][1].update(materialization='EXISTING_ALLOCATION_TEMPLATE'),
           rule='invented_allocation_exists')
    reject('issue_called_release', arguments(),
           lambda a: a[-1]['uses'][0]['release'].update(issue_is_not_release=False), rule='release_rights_missing')
    reject('unproved_release_right', arguments(candidate=0, real=True),
           lambda a: a[-1]['uses'][0]['release']['candidate_waits'][0]['known_rights'].update(execution_complete=True),
           rule='release_wait_or_right_changed')
    reject('stale_contract', arguments(), lambda a: a[2].update(id='changed'), rebound=False,
           rule='storage_request_inputs_changed')
    reject('stale_IR_extent', arguments(),
           lambda a: a[4]['stages']['after_address'].update(ir_digest='changed'), rebound=False,
           rule='storage_request_inputs_changed')
    reject('wrong_iteration_locator_rebound', arguments(),
           lambda a: a[-1]['uses'][0]['IR_use']['sites']['after_address']['iteration_bindings'][0].update(ordinal=99),
           rule='IR_use_locator_changed')
    reject('wrong_region_locator_rebound', arguments(),
           lambda a: a[-1]['uses'][0]['IR_use'].update(region=[[0, 1], [0, 1]]), rule='IR_use_locator_changed')
    # A candidate itself is changed and freshly described. Its definite value
    # corruption must be rejected by the independent plan interpreter.
    a = arguments()
    for entry in a[1]['allocations'].values():
        if entry['space'] == 'LMEM': entry['native']['address'] = 0
    a[-1] = S.describe_storage_requirements(*a[:-1])
    reject('overlapping_versions_fresh_request', a, lambda a: None, rule='wrong_value_or_version')
    a = arguments('two_live_local')
    local = [x for x in a[1]['allocations'].values() if x['space'] == 'LMEM']
    local[0]['native']['address'] = local[1]['native']['address']
    a[-1] = S.describe_storage_requirements(*a[:-1])
    reject('borrow_other_native_address_fresh_request', a, lambda a: None, rule='wrong_value_or_version')
    # Scope rejection stays separate from a known structural violation.
    a = arguments(candidate=0, real=True)
    a[0]['tasks'][0]['accesses'][1]['may_alias'] = ['unknown-peer']
    a[-1] = S.describe_storage_requirements(*a[:-1])
    out = S.check_storage_requirements(*a)
    assert out['structural_status'] == 'UNKNOWN' and not a[-1]['values'], out
    results.append({'case': 'unknown_alias_no_exact_definitions', 'check': out})
    reject('UNKNOWN_does_not_mask_INVALID', a, lambda a: a[-1].update(execution_allowed=True),
           rule='storage_request_cannot_apply')
    a = arguments()
    access=a[0]['tasks'][0]['accesses'][1]
    access['region']=[[lo,hi-(i==0)] for i,(lo,hi) in enumerate(access['region'])]
    a[-1] = S.describe_storage_requirements(*a[:-1])
    out = S.check_storage_requirements(*a)
    assert not a[-1]['values'] and out['structural_status'] == 'UNKNOWN', out
    results.append({'case': 'partial_region_no_exact_definitions', 'check': out})
    return results
