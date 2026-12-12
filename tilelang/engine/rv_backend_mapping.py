# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Describe an unapplied plan; this module emits no SDK or executable program."""
from copy import deepcopy
import json
from .rv_contracts import digest
from .rv_evidence import admit_evidence, collect_evidence, WAIT_RIGHTS
from .rv_mapping_types import MappingDescription, mapping_rules, fingerprints, plain, wire_equal
from .rv_c_observation import operation_call, config_calls, calls, inspect_c, UnsupportedC


def _binding_comparison(program, plan, validation, observed_program, observation):
    """Compare identities/geometry with the control artifact, never allocate.

    This is a difference report alongside the independent checks. In particular,
    intersecting conservative envelopes are NOT reported as definite conflicts.
    Synthetic native metadata is retained as a hypothesis, not native evidence.
    """
    tasks = {t['name']: t for t in observed_program['tasks']} if observed_program else {}
    rows, configs = [], []
    pending = []
    for index, event in enumerate(plan['events']):
        name = event.get('task')
        task = next((t for t in program['tasks'] if t['name'] == name), None)
        if event['kind'] == 'wait':
            pending = [n for n in pending if n not in event['covers']]
        elif event['kind'] == 'configure' and task:
            states = {s['storage'] for s in task['states']}
            shared = [{'task': n, 'states': sorted(states & {s['storage'] for s in t['states']})}
                      for n in pending for t in program['tasks'] if t['name'] == n
                      and states & {s['storage'] for s in t['states']}]
            configs.append({'event': index, 'task': name, 'states': deepcopy(task['states']),
                            'prior_issues_without_declared_covering_wait': shared,
                            'meaning': 'shared definitions; reuse rights come only from independent validation'})
        elif event['kind'] == 'issue' and task:
            pending.append(name)
            actual = tasks.get(name)
            same_task = actual is not None and task['origin'] == actual['origin'] and wire_equal(task['iteration'], actual['iteration'])
            for i, (access, aid) in enumerate(zip(task['accesses'], plan['bindings'][name])):
                allocation = plan['allocations'][aid]
                original = actual['accesses'][i] if same_task and i < len(actual['accesses']) else None
                same_object = original is not None and access['storage'] == original['storage'] == allocation['object']
                fields = sorted(set(allocation.get('native') or {}) | set((original or {}).get('native') or {}))
                changes = {k: {'candidate': (allocation.get('native') or {}).get(k),
                               'observed': ((original or {}).get('native') or {}).get(k)} for k in fields
                           if not wire_equal((allocation.get('native') or {}).get(k), ((original or {}).get('native') or {}).get(k))}
                region_matches = original is not None and all(wire_equal(access[k], original[k]) for k in ('region','space','mode'))
                matched = same_object and region_matches and allocation['version'] == 0 and not changes
                instance = (observation or {}).get('instances', {}).get(name, {})
                operands = instance.get('operands', [])
                rows.append({'task': name, 'origin': task['origin'], 'iteration': deepcopy(task['iteration']),
                    'operand': i, 'access': deepcopy(access), 'candidate_allocation': aid,
                    'candidate_binding': deepcopy(allocation), 'observed_access': deepcopy(original),
                    'observed_object': deepcopy((observed_program or {}).get('objects', {}).get(access['storage'])),
                    'actual_C_operand': deepcopy(operands[i]) if i < len(operands) else None,
                    'native_field_changes': changes,
                    'status': 'UNKNOWN_NO_CONTROL_BINDING' if original is None else
                              'OBSERVED_ORIGINAL_BINDING' if matched else 'NOT_THE_OBSERVED_BINDING',
                    'control_C_operand_verified': bool(observation and
                        observation.get('structure') == 'MATCHED_SUPPORTED_C_STRUCTURE' and i < len(operands)),
                    'requires_IR_binding_or_version': None if original is None else
                        not same_object or not region_matches or allocation['version'] != 0 or any(k != 'envelope' for k in changes),
                    'coordinates': 'per_lane_native_envelope' if access['space'] == 'LMEM' else 'logical_tensor',
                    'meaning': 'IR binding identity/geometry; actual C verification is separate; not an allocation or overlap proof'})
    issue_order = [e['task'] for e in plan['events'] if e['kind'] == 'issue']
    return {'operands': rows, 'configuration_uses': configs,
            'candidate_issue_order': issue_order,
            'observed_issue_order': (observation or {}).get('issue_order'),
            'issue_order_matches': issue_order == observation['issue_order'] if observation and 'issue_order' in observation else None,
            'candidate_waits': [{'event': i, **deepcopy(e)} for i,e in enumerate(plan['events']) if e['kind'] == 'wait'],
            'actual_waits': {k: deepcopy((observation or {}).get(k)) for k in ('body_waits','wrapper_wait')},
            'independent_plan_violations': deepcopy(validation['violations']),
            'semantic_and_resource_obligations': deepcopy(validation['obligations']),
            'resource_limits': deepcopy(validation.get('resource_limits')),
            'control_C_is_candidate_output': False}


def describe_candidates(program, contract, context, preview, code=None, *, real_origin=None, ir_index=None):
    """Bounded M4 -> M5 integration. No proposal is applied or executed.

    real_origin is an optional comparison source for EXPLICIT synthetic tests.
    It never supplies the projected contract with real evidence or vice versa.
    Provenance receipts detect stale/mixed inputs, not a malicious author who
    replaces a whole bundle. Fresh plan and mapping checks remain mandatory.
    """
    from .rv_plan_verify import verify_plan
    from .rv_mapping_verify import check_mapping
    out = {'status': 'CANDIDATE_MAPPING_DIAGNOSTIC', 'compiler_only': True,
           'applied_to_IR': False, 'execution_allowed': False, 'board_allowed': False,
           'automatic_application_allowed': False, 'candidates': [], 'diagnostics': [],
           'cached_candidate_verdicts_used': False}
    try:
        inputs = [digest(x) for x in (program, contract, context)]
        out['inputs'] = inputs
        out['preview_digest'] = digest(preview)
        out['code_digest'] = digest(code)
        out['real_origin_digest'] = digest(real_origin)
        if not isinstance(preview, dict) or preview.get('kind') != 'BOUNDED_ASYNC_PLAN_PREVIEW':
            out.update(status='NO_ASYNC_PREVIEW'); return out
        out['proposal_status'] = preview.get('status')
        out['stopped'] = deepcopy(preview.get('stopped', []))
        candidates = preview.get('candidates')
        if not isinstance(candidates, list): raise ValueError('malformed_candidate_list')
        # Failed proposal envelopes need not carry input receipts. They cannot
        # authorize a candidate, and retain their distinct failure explanation.
        if not candidates and preview.get('status') in ('proposal_failed','INVALID_ANALYSIS_BUDGET'):
            out.update(status='PROPOSAL_UNAVAILABLE', diagnostics=deepcopy(preview.get('diagnostics', []))); return out
        if preview.get('input_fingerprints') != inputs or preview.get('binding_version') != 'rv-async-inputs-v1':
            raise ValueError('candidate_preview_source_mismatch')
        limit = preview.get('limits', {}).get('max_candidates')
        steps = preview.get('limits', {}).get('max_steps_per_strategy')
        if (type(limit) is not int or not 1 <= limit <= 3 or type(steps) is not int or not 1 <= steps <= 4096
                or len(candidates) > limit or len(program['tasks']) > 32):
            out['unprocessed_count'] = len(candidates)
            raise ValueError('candidate_mapping_budget_exhausted')
        synthetic = contract.get('kind') == 'synthetic' and context.get('domain') == 'synthetic_test'
        if (contract.get('kind') == 'synthetic') != (context.get('domain') == 'synthetic_test'):
            raise ValueError('candidate_mapping_domain_mismatch')
        out['domain'] = 'synthetic' if synthetic else 'real'
        observed_program, observed_code = (program, code) if not synthetic else (None, None)
        if real_origin is not None:
            if not synthetic or program.get('projection', {}).get('source_program_digest') != digest(real_origin['program']):
                raise ValueError('projection_origin_mismatch')
            observed_program, observed_code = real_origin['program'], real_origin['code']
        observation = inspect_c(observed_program, observed_code) if observed_code is not None else None
        # The C observer may retain an input iteration list. Returning a
        # detached report prevents clients from mutating the compiler input.
        out['control_observation'] = deepcopy(observation)
        evidence = collect_evidence(program, contract, context, code=None if synthetic else code)
        rules = mapping_rules('synthetic', contract['waits']['all']['coverage']) if synthetic else mapping_rules('real')
        out['rules'] = rules
        out['evidence'] = evidence.as_dict()
        for index, candidate in enumerate(candidates):
            row = {'index': index, 'status': 'INVALID', 'diagnostics': [], 'applied_to_IR': False}
            out['candidates'].append(row)
            try:
                if not isinstance(candidate, dict): raise ValueError('malformed_candidate')
                strategy, plan = candidate['strategy'], candidate['plan']
                row.update(strategy=strategy, plan_digest=digest(plan), source_inputs=inputs)
                if (type(candidate.get('index')) is not int or candidate['index'] != index or
                        candidate.get('binding') != digest([inputs, index, strategy, plan])):
                    raise ValueError('candidate_binding_mismatch')
                if not isinstance(plan, dict) or not isinstance(plan.get('events'), list) or len(plan['events']) > 1024:
                    raise ValueError('candidate_event_budget_or_format')
                # Retention/verification from the proposer are intentionally not read.
                validation = verify_plan(program, plan, contract, context)
                row['plan_check'] = validation.as_dict()
                mapping = describe_mapping(program, plan, contract, context, validation, evidence, rules,
                                           None if synthetic else code)
                checked = check_mapping(program, plan, contract, context, validation, evidence, rules, mapping,
                                        None if synthetic else code).as_dict()
                row.update(status='CHECKED', mapping=mapping.as_dict(), mapping_check=checked)
                row['binding_comparison'] = _binding_comparison(program, plan, row['plan_check'], observed_program, observation)
                row['binding_comparison']['configuration_capture_contract'] = deepcopy(
                    contract.get('facts', {}).get('configuration_capture_at_issue'))
                row['binding_comparison']['resource_context'] = deepcopy(context.get('resources'))
                # Preserve strict M5 rejection, separately from plan legality.
                c_violations = [x for x in checked['violations'] if
                    x['rule'].startswith(('C:', 'actual_', 'candidate_address_', 'mapped_issue_', 'mapped_configuration_'))]
                binding_gaps = [{'task': x['task'], 'operand': x['operand'], 'status': x['status']}
                                for x in row['binding_comparison']['operands']
                                if x['status'] != 'OBSERVED_ORIGINAL_BINDING']
                row['implementation_match'] = {
                    'domain': 'SYMBOLIC_ONLY' if synthetic else 'ACTUAL_CONTROL_C',
                    'status': 'NOT_A_REAL_C_CHECK' if synthetic else
                        'REJECTED' if c_violations else
                        'BINDING_NOT_OBSERVED' if binding_gaps else
                        'STRUCTURE_MATCH_ONLY' if checked['structural_status'] == 'MATCHED_SUPPORTED_C_STRUCTURE' else 'UNKNOWN',
                    'actual_C_violations': deepcopy(c_violations),
                    'binding_gaps': binding_gaps,
                    'strict_mapping_status': checked['status'],
                    'control_C_is_candidate_output': False}
                if ir_index is not None:
                    # An additive diagnostic must never erase M21's verdicts.
                    try:
                        from .rv_storage_requirements import describe_storage_requirements, check_storage_requirements
                        request = describe_storage_requirements(
                            program, plan, contract, context, ir_index, observed_program)
                        row['storage_requirements'] = request
                        row['storage_requirements_check'] = check_storage_requirements(
                            program, plan, contract, context, ir_index, observed_program, request)
                    except Exception as exc:
                        row['storage_requirements'] = {
                            'status': 'storage_analysis_failed', 'applied_to_IR': False,
                            'diagnostics': [type(exc).__name__ + ': ' + str(exc)]}
            except Exception as exc:
                row['status'] = 'ANALYSIS_FAILED' if not isinstance(exc, (ValueError, KeyError, TypeError, IndexError)) else 'INVALID'
                row['diagnostics'].append(type(exc).__name__ + ': ' + str(exc))
        if not candidates: out['status'] = 'NO_CANDIDATES'
        return out
    except Exception as exc:
        out['status'] = 'CANDIDATE_ANALYSIS_REJECTED'
        out['diagnostics'].append(type(exc).__name__ + ': ' + str(exc))
        return out


def describe_mapping(program, plan, contract, context, validation, evidence, rules, code=None):
    if not hasattr(validation, 'is_current') or not validation.is_current(program, plan, contract, context):
        raise ValueError('plan validation is stale or absent')
    admission = admit_evidence(program, contract, context, evidence, code)
    tasks = {t['name']: t for t in program['tasks']}
    events, blockers = [], []
    synthetic = rules['domain'] == 'synthetic'
    for index, event in enumerate(plan['events']):
        row = {'plan_index': index, 'kind': event['kind']}
        if event['kind'] in ('issue', 'configure'):
            name = event['task']; t = tasks[name]
            row.update(task=name, origin=t['origin'], iteration=deepcopy(t['iteration']),
                       task_digest=digest(t), states=deepcopy(t['states']), instruction_class=t['resource'])
            if synthetic and name in plan.get('load_tr', {}):
                row['synthetic_destination_TR'] = plan['load_tr'][name]
            fragment = t['source'].get('emitted_c', '')
            if event['kind'] == 'configure':
                row['target'] = rules['configure'] if synthetic else 'observed.configuration'
                row['definitions'] = deepcopy(t['states'])
                row['calls'] = [] if synthetic else config_calls(fragment)
            else:
                row['operation'] = t['operation']
                row['actual_call'] = None
                if synthetic: row['target'] = rules['issue']
                else:
                    try: row['actual_call'] = operation_call(fragment)
                    except UnsupportedC as exc: blockers.append(str(exc))
                    row['target'] = row['actual_call']['name'] if row['actual_call'] else None
                row['operands'] = []
                for i,(a,aid) in enumerate(zip(t['accesses'],plan['bindings'][name])):
                    alloc = plan['allocations'][aid]
                    row['operands'].append({'index':i,'storage':a['storage'],'mode':a['mode'],
                        'region':deepcopy(a['region']),'space':a['space'],'may_alias':a['may_alias'],
                        'allocation':aid,'version':alloc['version'],'native':deepcopy(alloc['native']),
                        'coordinates':'native_per_lane_with_layout' if a['space']=='LMEM' else 'logical_tensor'})
        elif event['kind']=='wait':
            prefix='waits.'+event['rule']+'.'
            row.update(rule=event['rule'], covers=deepcopy(event['covers']), target=rules['wait'],
                       coverage=rules['coverage'], rights={k:admission['grants'].get(prefix+k) for k in WAIT_RIGHTS},
                       instruction_classes=deepcopy(contract['waits'].get(event['rule'],{}).get('classes',[])))
            row['actual_call'] = None
            if not synthetic and code is not None:
                observed = [c for c in calls(code['source']) if c['name']=='rvt_sync_i']
                row['actual_call'] = observed[-1] if len(observed)==1 else None
                blockers.append('observed sync request is not an admitted wait/reuse/host-visibility guarantee')
        elif event['kind']=='release':
            row['allocation']=event['allocation'];row['target']='analysis.release'
        else:
            blockers.append('unsupported mapping event:' + event['kind'])
        events.append(row)
    data={'schema':1,'kind':'NON_EXECUTABLE_MAPPING_DESCRIPTION','executable':False,'execution_authorized':False,
          'inputs':fingerprints(program,plan,contract,context,validation,evidence,rules,code),
          'rule_version':rules['version'],'domain':rules['domain'],'events':events,
          'resources':deepcopy(context.get('resources')),'allocations':deepcopy(plan['allocations']),
          'final_consumers':deepcopy(plan['final_consumers']),
          'evidence_admission':admission,'blockers':blockers,
          'meaning':'diagnostic event description only; no plan applied and no execution permission'}
    return MappingDescription(json.dumps(data,sort_keys=True,allow_nan=False))


def repropose_global(program, contract, context):
    """Explicit synthetic restriction: a NEW contract, plan and verification.

    No in-place coverage rewrite and no reuse of an earlier validation result.
    A real unknown backend must supply reviewed evidence first.
    """
    if contract['kind']!='synthetic' or context.get('domain')!='synthetic_test':
        raise ValueError('global reproposal requires explicit synthetic capability')
    from .rv_async_proposals import propose_async_plans
    new = deepcopy(contract)
    for rule in new['waits'].values(): rule['coverage']='all_prior_tasks'
    out=propose_async_plans(program,new,context)
    return {'source_contract_digest':digest(contract),'planning_contract':new,
            'planning_contract_digest':digest(new),'preview':out,'prior_validation_reused':False}


def preview_safely(analysis, source, source_identity=None):
    """Real compilation diagnostic entry, isolated from code generation."""
    try:
        from .rv_plan_verify import verify_plan
        from .rv_mapping_verify import check_mapping
        p,q,c,ctx=(analysis[k] for k in ('lifecycle','plan','capability_contract','verification_context'))
        code={'source':source,'events':analysis['emission_events'],'format':'rv-copy-add-C-v1',
              'producer':{'observation_api':'target.build.tilelang_tpu_explain',
                          'IR_digests':{k:digest(v) for k,v in analysis.get('stages',{}).items()},
                          'identity':deepcopy(source_identity)}}
        v=verify_plan(p,q,c,ctx)
        evidence=collect_evidence(p,c,ctx,code=code)
        rules=mapping_rules('real')
        mapping=describe_mapping(p,q,c,ctx,v,evidence,rules,code)
        result=check_mapping(p,q,c,ctx,v,evidence,rules,mapping,code).as_dict()
        out = {'status':'MAPPING_DIAGNOSTIC','compiler_only':True,'applied_to_IR':False,
                'mapping':mapping.as_dict(),'check':result,'evidence':evidence.as_dict(),
                'rules':rules,'code_observation':code,'original_C_fallback':True}
        if 'plan_preview' in analysis:
            try:
                out['candidate_mappings'] = describe_candidates(p,c,ctx,analysis['plan_preview'],code,
                    ir_index=analysis.get('allocation_use_index'))
            except Exception as exc:
                # A new diagnostic must not discard the original mapping result.
                out['candidate_mappings'] = {'status':'candidate_analysis_failed', 'candidates':[],
                    'applied_to_IR':False,'execution_allowed':False,
                    'diagnostics':[type(exc).__name__+': '+str(exc)]}
        return out
    except Exception as exc:
        return {'status':'mapping_analysis_failed','compiler_only':True,'applied_to_IR':False,
                'execution_allowed':False,'original_C_fallback':True,
                'diagnostics':[type(exc).__name__+': '+str(exc)]}
