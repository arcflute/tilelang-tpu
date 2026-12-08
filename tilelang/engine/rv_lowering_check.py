# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent, finite inspection of native-emitted quarantined Copy text.

No import of the lowering producer or its decisions. Semantic checking is the
independent plan verifier; C structure is recovered from actual text against IR
operands, original emission observations and native allocation coordinates.
"""
from copy import deepcopy
import re
from .rv_contracts import digest
from .rv_evidence import raw_sha
from .rv_c_observation import inspect_c, calls, UnsupportedC
from .rv_plan_verify import verify_plan
from .rv_validation_boundary import check_handoff, validation_goal


def _without_wait_lines(source):
    """Comparison only, NEVER code generation. Remove just observed statements.

    Keeping every other byte covers headers, preprocessor, ABI and whitespace.
    It is not the off/explain equality test (that comparison is fully literal).
    """
    spans = []
    for c in calls(source):
        if c['name'] != 'rvt_sync_i': continue
        lo = source.rfind('\n', 0, c['offset']) + 1
        hi = source.find('\n', c['end'])
        if hi < 0: raise UnsupportedC('wait must be a complete generated line')
        if source[lo:c['offset']].strip() or source[c['end']:hi].strip() != ';':
            raise UnsupportedC('unrecognized wait statement/control')
        spans.append((lo, hi+1))
    for lo, hi in reversed(spans): source = source[:lo]+source[hi:]
    return source


def check_candidate(program, plan, contract, context, validation, reference, evidence, rules, candidate):
    bad, gaps = [], []
    out = {'status': 'UNKNOWN', 'structure': 'UNKNOWN', 'violations': bad, 'obligations': gaps,
           'execution_allowed': False, 'automatic_application_allowed': False,
           'full_chain_ready': False, 'complete_compilable_C': False}
    try:
        d = candidate.as_dict() if hasattr(candidate, 'as_dict') else deepcopy(candidate)
        out['input_fingerprints'] = [digest(x) for x in (program, plan, contract, context, reference, evidence, rules)]
        out['candidate_fingerprint'] = digest(d)
        fresh = verify_plan(program, plan, contract, context)
        fv = fresh.as_dict()
        if not validation.is_current(program, plan, contract, context) or digest(validation.as_dict()) != digest(fv):
            bad.append('stale_plan_validation')
        if fv['status'] == 'INVALID': bad.append('invalid_input_plan')
        if validation_goal(context)['scope'] != 'kernel': bad.append('kernel_goal_required')
        if d.get('inputs') != out['input_fingerprints']: bad.append('input_identity_changed')
        if digest(d.get('validation')) != digest(fv): bad.append('candidate_validation_mismatch')
        if check_handoff(program, plan, contract, context, fresh, d.get('host_handoff'))['status'] != 'BOUND_HANDOFF':
            bad.append('missing_or_changed_host_handoff')
        bound = rules.get('version') == 'rvt-model-serial-copy-v1'
        if (d.get('kind') != ('BOUND_MODEL_TEXT' if bound else 'QUARANTINED_RV_DRAFT') or d.get('schema') != 1 or
                any(d.get(k) is not False for k in ('executable', 'execution_allowed', 'automatic_application_allowed'))):
            bad.append('quarantine_metadata_changed')
        if d.get('parameters_bound') is not bound: bad.append('parameter_binding_metadata_changed')
        text = d['candidate_source']
        guard = '#error TILELANG_RV_UNADMITTED_CANDIDATE_DO_NOT_COMPILE\n'
        if bound:
            from .rv_model_binding import MODEL_GUARD
            guard=MODEL_GUARD
        if not text.startswith(guard): bad.append('missing_unconditional_compile_rejection')
        if d.get('candidate_sha256') != raw_sha(text): bad.append('candidate_C_hash_changed')
        expected_code = {'reference_C': raw_sha(reference['source']), 'candidate_C': raw_sha(text),
                         'rules': digest(rules), 'evidence': digest(evidence), 'producer': digest(reference['producer'])}
        if d.get('code_identity') != expected_code or validation_goal(context)['code_identity'] != expected_code:
            bad.append('reference_rule_evidence_output_identity_mismatch')
        parameters = [{'tag': f'TILELANG_RV_UNBOUND_TAG_{i}', 'engine': f'TILELANG_RV_UNBOUND_ENGINE_{i}'} for i in range(2)]
        expected_rules = {'version': 'rvt-global-unbound-v1', 'scope': program['scope'],
            'api_observed': 'rvt_sync_i', 'coverage_requested': 'all_prior_tasks', 'coverage_admitted': None,
            'tag_rule': None, 'engine_rule': None, 'semantic_provider': None, 'parameters': parameters,
            'status': 'UNBOUND', 'execution_allowed': False}
        if bound:
            from .rv_model_binding import bound_rules, validate_bound_rules
            try:
                validate_bound_rules(rules,program['scope'])
                expected_rules=bound_rules(program['scope'],rules.get('builds'))
                parameters=expected_rules['parameters']
            except (ValueError,TypeError):
                bad.append('unreviewed_model_rule')
        if digest(rules) != digest(expected_rules) or d.get('unbound') != ([] if bound else parameters):
            bad.append('unadmitted_rule_or_parameter_binding')
        ts = program['tasks']; names = [t['name'] for t in ts]
        if len(ts) != 2 or len(set(names)) != 2: raise UnsupportedC('two unique task instances required')
        for i, t in enumerate(ts):
            if (t['operation'] != 'tl.tpu.copy' or t['iteration'] or t['unknown'] or
                    t['source'].get('execution_condition') != 'finite_unconditional' or
                    [a['space'] for a in t['accesses']] != (['GMEM','LMEM'] if i == 0 else ['LMEM','GMEM'])):
                raise UnsupportedC('outside Copy N1 pilot')
            if len(t['source'].get('operand_origins', [])) != 2: raise UnsupportedC('two operand origins required')
            for a, meta in zip(t['accesses'], t['source']['operand_origins']):
                shape = meta['logical_shape']
                if (a['may_alias'] or meta['dtype'] != 'float16' or len(shape) != 2 or
                        any(type(x) is not int or x <= 0 for x in shape) or digest(a['region']) != digest([[0,x] for x in shape])):
                    raise UnsupportedC('alias/partial/dynamic/non-FP16 tile')
        if ts[0]['accesses'][1] != dict(ts[1]['accesses'][0], mode=2): bad.append('local_copy_object_changed')
        for t in ts:
            if plan['bindings'][t['name']] != [a['storage']+'/v0' for a in t['accesses']]:
                bad.append('original_version_binding_changed')
        if set(plan['allocations']) != {k+'/v0' for k in program['objects']}: bad.append('allocation_set_changed')
        for aid, a in plan['allocations'].items():
            if (a['version'] != 0 or aid != a['object']+'/v0' or
                    a['native'] != program['objects'][a['object']]['native']): bad.append('original_native_allocation_changed')
        if len(plan['events']) != 6: bad.append('event_count_mismatch')
        for i, event in enumerate(plan['events']):
            group, phase = divmod(i,3)
            if group >= 2: break
            if event['kind'] != ('configure', 'issue', 'wait')[phase]: bad.append('event_order_mismatch')
            if phase < 2 and event.get('task') != names[group]: bad.append('task_origin_or_issue_order_mismatch')
            if phase == 2 and (event.get('rule') != 'all' or event.get('covers') != names[:group+1]):
                bad.append('global_prefix_wait_coverage_mismatch')
        original = inspect_c(program, reference)
        out['reference_observation'] = original
        if original['structure'] != 'MATCHED_SUPPORTED_C_STRUCTURE': raise UnsupportedC('reference C not fully observed')
        # Changing this STRUCTURAL observation copy's identity does not grant a
        # semantic fact to the new C. Original contract/program scope is retained.
        structural = deepcopy(program)
        structural['scope']['code_id'] = 'generated-C-sha256:'+raw_sha(text)
        actual = inspect_c(structural, dict(reference, source=text), stage_waits=True)
        out['actual_observation'] = actual
        bad.extend(actual['violations']); gaps.extend(actual['obligations'])
        waits = calls(text)
        waits = [w for w in waits if w['name'] == 'rvt_sync_i']
        if len(waits) != 2: bad.append('stage_wait_or_final_drain_missing_or_duplicated')
        for i, w in enumerate(waits[:2]):
            if w['args'] != [parameters[i]['tag'], parameters[i]['engine']]: bad.append('wait_parameter_rule_mismatch')
        if len(actual.get('body_waits', [])) != 1: bad.append('one_intermediate_wait_required')
        if all(n in actual['instances'] for n in names) and len(waits) == 2:
            base = actual['function_body_offset']
            first, second = [actual['instances'][n] for n in names]
            first_end = base + first['span_in_function'][0] + first['call']['end']
            second_begin = base + second['span_in_function'][0]
            if not first_end < waits[0]['offset'] < second_begin: bad.append('wait_not_before_consumer_and_reconfiguration')
            if waits[1]['offset'] != actual['wrapper_offset']+actual['wrapper_wait']['offset']:
                bad.append('final_wait_not_at_wrapper_exit')
        if _without_wait_lines(text[len(guard):]) != _without_wait_lines(reference['source']):
            bad.append('unaccounted_C_or_ABI_or_preprocessor_change')
        # Sidecar is additional evidence only: the preceding checks use actual
        # C and original IR, never trust a claimed "passed" or event count.
        native = d['native_events']
        kept = [e for e in native if e['kind'] not in ('candidate_wait', 'lifecycle')]
        ref_kept = [e for e in reference['events'] if e['kind'] != 'lifecycle']
        if digest(kept) != digest(ref_kept): bad.append('native_configuration_or_allocation_observation_changed')
        native_waits = [e for e in native if e['kind'] == 'candidate_wait']
        if len(native_waits) != 2: bad.append('native_wait_observation_missing')
        for i, e in enumerate(native_waits[:2]):
            if any(e.get(k) != v for k, v in dict(parameters[i], plan_index=str(2+3*i),
                rule=rules['version'], binding='MODEL_ONLY' if bound else 'UNBOUND').items()): bad.append('native_wait_observation_mismatch')
        out['guarantee_requirements'] = [
            {'before': 'second issue', 'right': 'execution_complete', 'tasks': names[:1],
             'reason': 'serial pilot requires completion, not just submission order'},
            {'before': 'second issue', 'right': 'device_visible', 'tasks': names[:1],
             'reason': 'store reads the load result'},
            {'before': 'second configure', 'right': 'configuration_reusable OR independently proved capture',
             'states': sorted({s['storage'] for s in ts[0]['states']} & {s['storage'] for s in ts[1]['states']}),
             'reason': 'same original configuration objects cannot be overwritten while in use'},
            {'before': 'kernel exit', 'right': 'execution_complete/source_reusable/target_reusable/configuration_reusable',
             'tasks': names, 'reason': 'all actual data/configuration leases must finish; not a host obligation'}]
        out['guarantees_not_used_by_kernel'] = [
            {'right': 'host_visible', 'reason': 'exported in the bound host handoff, not discharged'},
            {'right': 'configuration_capture_at_issue', 'reason': 'no early configure: require reuse at the preceding wait instead'},
            {'right': 'store_result_device_visible', 'reason': 'no later device reader in this one-call pilot'},
            {'right': 'physical_engine_parallelism/queue_depth', 'reason': 'serial completion structure only; no physical capacity fact invented'}]
        out['kernel_validation'] = fv['status']
        out['host_handoff'] = d.get('host_handoff')
        out['structure'] = 'MISMATCH' if bad else 'UNKNOWN' if gaps else 'MATCHED_BOUND_MODEL_TEXT' if bound else 'MATCHED_UNBOUND_WAIT_DRAFT'
        out['complete_compilable_C'] = bool(bound and not bad and not gaps)
        gaps.extend(['model parameters bound; hardware ownership/reuse remain unadmitted' if bound else 'wait tag/engine ownership, coverage and reuse are UNBOUND',
                     'reference observations do not admit source release/device visibility/configuration reuse',
                     'host runtime visibility is a separate unclosed handoff; no host runtime inspected'])
    except (KeyError, ValueError, TypeError, AttributeError, IndexError) as exc:
        gaps.append('unsupported_candidate_inspection:'+type(exc).__name__+': '+str(exc))
    out['status'] = 'INVALID' if bad else 'UNKNOWN'
    if bad: out['structure'] = 'MISMATCH'
    return out


def check_is_current(result, *args):
    """No mutable certificate/cache authorizes reuse: independently recheck."""
    return digest(result) == digest(check_candidate(*args))
