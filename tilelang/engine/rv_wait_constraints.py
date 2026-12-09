# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Non-executable body-wait obligations over the existing finite event checker.

The explicit domain retains original issue order, values, native storage and
configuration identities. It permits hypothetical placement of waits/configure
events; it does NOT assert that multiple outstanding commands are supported.
The old serial verifier runs separately and is never weakened. This module has
no lowering/emitter/runtime entry, and cannot supply an executable artifact.
"""
from copy import deepcopy
from dataclasses import dataclass
import json
from .rv_contracts import digest, known
from .rv_lifecycle import original_plan
from .rv_plan_verify import verify_plan
from .rv_validation_boundary import kernel_context
from .rv_evidence import collect_evidence, admit_evidence, raw_sha
from .rv_c_observation import inspect_c
from .rv_resources import resource_context

DOMAIN = 'copy-body-wait-obligations-v1'


@dataclass(frozen=True)
class WaitChangeResult:
    payload: str
    identities: tuple

    def as_dict(self):
        return json.loads(self.payload)

    def is_current(self, program, baseline, candidate, contract, context, reference, evidence):
        try:
            return self.identities == tuple(digest(x) for x in (
                program, baseline, candidate, contract, context, reference, evidence))
        except (TypeError, ValueError):
            return False


def serial_analysis_plan(program):
    """Propose full waits as an analysis control, not as existing normal C."""
    q = original_plan(program)
    events, issued = [], []
    for t in program['tasks']:
        name = t['name']; issued.append(name)
        if any(s['mode'] & 2 for s in t['states']):
            events.append({'kind': 'configure', 'task': name})
        events += [{'kind': 'issue', 'task': name},
                   {'kind': 'wait', 'rule': 'all', 'covers': list(issued), 'site': 'body'}]
    events.append({'kind': 'wait', 'rule': 'all', 'covers': list(issued), 'site': 'wrapper'})
    q['events'] = events
    return q


def propose_change(baseline, *, remove_wait=None, move_event=None, before=None):
    """Finite edit, with no legality decisions. Coverage changes are explicit.

    The resulting complete plan is independently rechecked. This is not an SDK
    selective-wait interface; every retained all-prior wait names its new prefix.
    """
    q = deepcopy(baseline)
    if remove_wait is not None:
        if move_event is not None or q['events'][remove_wait]['kind'] != 'wait':
            raise ValueError('expected one wait deletion')
        q['events'].pop(remove_wait)
    elif move_event is not None:
        if type(before) is not int or not 0 <= before <= len(q['events']):
            raise ValueError('finite destination required')
        event = q['events'].pop(move_event)
        q['events'].insert(before - (before > move_event), event)
    issued = []
    for event in q['events']:
        if event['kind'] == 'issue': issued.append(event['task'])
        if event['kind'] == 'wait': event['covers'] = list(issued)
    return q


def analysis_context(program, baseline, context, reference):
    """Independent context, not a field in a candidate plan.

    The domain fingerprints the entire resource policy. Native allocations and
    version bindings cannot be edited here. Unknown credits remain UNKNOWN even
    when metadata-read completion has a scoped implementation deduction.
    """
    ctx = kernel_context(context, code_identity={'reference_C': raw_sha(reference['source']),
                         'producer': digest(reference.get('producer'))}, serial_original_storage=False)
    ctx['wait_change_domain'] = {'version': DOMAIN, 'program': digest(program),
        'baseline': digest(baseline), 'resources': digest(ctx['resources']),
        'reference': digest(reference), 'original_issue_order': True,
        'native_storage_unchanged': True, 'compiler_only': True,
        'execution_allowed': False}
    return ctx


def _remedy(rule):
    if any(x in rule for x in ('source', 'target_overwrite', 'release_with')):
        return 'retain completion/release wait; independent storage or new versions need a separate validated plan'
    if any(x in rule for x in ('visible', 'value', 'numerical', 'definition', 'dependency')):
        return 'retain producer/consumer wait or supply an applicable ordering AND visibility guarantee'
    if 'configuration' in rule:
        return 'retain wait or prove successful-return read completion of each shared configuration field'
    if any(x in rule for x in ('resource', 'capacity', 'budget', 'outstanding', 'reserved')):
        return 'supply independent capacity/reservation/credit evidence; candidate cannot enlarge it'
    if 'effect' in rule or 'unknown' in rule:
        return 'model the specific implicit effect; completion alone cannot erase it'
    if 'host' in rule or 'exit' in rule or 'completion' in rule:
        return 'retain final drain and separate host handoff obligations'
    return 'preserve original binding/order or narrow the supported analysis domain'


def check_wait_change(program, baseline, candidate, contract, context, reference, evidence):
    """Independent of propose_change/serial_analysis_plan; checks every prefix.

    INVALID means a concrete finite-contract violation, not an observed failure of
    the original kernel. UNKNOWNs cannot hide INVALIDs; local config facts cannot
    turn the complete kernel or execution permit into VALID.
    """
    args = (program, baseline, candidate, contract, context, reference, evidence)
    identities = tuple(digest(x) for x in args)
    p, b, q, c, ctx, ref, ev = deepcopy(args)
    bad, gaps, local = [], [], []
    def invalid(rule, detail=None):
        bad.append({'rule': rule, 'detail': detail, 'event_index': None})
    def unknown(rule, detail=None):
        gaps.append({'rule': rule, 'detail': detail, 'event_index': None})
    domain = ctx.get('wait_change_domain')
    expected = analysis_context(p, b, ctx, ref)['wait_change_domain']
    if domain != expected or ctx.get('verification_goal') != analysis_context(p, b, ctx, ref)['verification_goal']:
        invalid('wait_analysis_context_changed')
    if p['scope'].get('code_id') != 'generated-C-sha256:' + raw_sha(ref['source']) and c['kind'] != 'synthetic':
        invalid('actual_C_identity_changed')
    # Non-event parts are immutable in this domain (including final consumers,
    # dependencies/distances, versions, reserved geometry and task identities).
    if {k:v for k,v in q.items() if k != 'events'} != {k:v for k,v in b.items() if k != 'events'}:
        invalid('wait_change_modified_non_event_plan')
    names = [t['name'] for t in p['tasks']]
    baseline_order = [e.get('task') for e in b['events'] if e.get('kind') == 'issue']
    order = [e.get('task') for e in q['events'] if e.get('kind') == 'issue']
    if baseline_order != names or order != names:
        invalid('wait_domain_requires_original_issue_order')
    # Check the control independently, including a completion before each next
    # issue. A caller cannot supply an unsafe control to excuse the candidate.
    serial_ctx = deepcopy(ctx); serial_ctx.pop('wait_change_domain', None)
    serial_ctx['verification_goal']['serial_original_storage'] = True
    control = verify_plan(p, b, c, serial_ctx).as_dict()
    if control['status'] == 'INVALID': invalid('invalid_serial_control', control['violations'])
    admission = admit_evidence(p, c, ctx, ev, code=ref)
    for r in admission['violations']: invalid('evidence:' + r)
    observation = None
    structure_bound = True
    if c['kind'] == 'real':
        # This provider reviewed no new capacity/reserved/credit facts. A new
        # digest is not a review: reject self-filled resource assertions even
        # when a caller reconstructs context and evidence consistently. Only
        # task budget is policy; original allocator geometry remains separate.
        original_resources = resource_context(p)
        for key in ('capacity_per_lane', 'reserved_per_lane', 'outstanding_commands',
                    'outstanding_definition', 'max_versions_per_object', 'max_addresses_per_input_family'):
            if ctx['resources'].get(key) != original_resources[key]:
                invalid('unreviewed_real_resource:' + key)
        if not ref.get('producer', {}).get('identity'):
            unknown('compiler_producer_identity_missing')
        from .rv_copy_contracts import copy_subset
        try: copy_subset(p)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            unknown('unsupported_Copy_structure', str(exc)); structure_bound = False
        observation = inspect_c(p, ref)
        if observation['structure'] != 'MATCHED_SUPPORTED_C_STRUCTURE':
            structure_bound = False
            invalid('reference_C_or_native_structure_unverified', observation)
    allowed = {'configure', 'issue', 'wait'}
    for i, e in enumerate(q['events']):
        if e.get('kind') not in allowed: invalid('unsupported_wait_change_event', {'event': i, 'kind': e.get('kind')})
    result = verify_plan(p, q, c, ctx).as_dict()
    bad += result['violations']; gaps += result['obligations']
    # A preserved numerical/value/lifecycle proof is necessary, not sufficient
    # to remove a wait with independent effects (thread cleanup/errors/etc.).
    changed = b['events'] != q['events']
    if changed and c['kind'] != 'synthetic':
        unknown('body_wait_independent_effects_and_implicit_order',
                'M9 no-new-work tail proof does not apply across a new issue/configure; command storer, auto dependency and failure observables remain scoped obligations')
    elif changed and ctx.get('synthetic_wait_effects') != 'rights_only':
        unknown('wait_independent_effects_unknown')
    # Report granular local relations, not a replacement final legality judge.
    seen, ended = [], set()
    tasks = {t['name']: t for t in p['tasks']}
    returned = known(c['facts'].get('configuration_read_complete_on_issue_return'), c)
    captured = known(c['facts'].get('configuration_capture_at_issue'), c)
    for i,e in enumerate(q['events']):
        if e.get('kind') == 'wait':
            # Only use a separately validated wait for local explanations.
            rule = c['waits'].get(e.get('rule'), {})
            covers = e.get('covers', [])
            if (known(rule.get('facts', {}).get('configuration_reusable'), c) is True and
                    set(covers) <= set(seen) and
                    (rule.get('coverage') != 'all_prior_tasks' or set(covers) == set(seen)) and
                    not any(r.get('event_index') == i for r in bad)):
                ended.update(covers)
        elif e.get('kind') == 'issue' and e.get('task') in tasks: seen.append(e['task'])
        elif e.get('kind') == 'configure' and e.get('task') in tasks:
            t = tasks[e['task']]
            for prior in seen:
                if prior in ended: continue
                shared = sorted({s['storage'] for s in tasks[prior]['states']} & {s['storage'] for s in t['states'] if s['mode'] & 2})
                for state in shared:
                    established = (structure_bound and domain == expected and not admission['violations'] and
                                   (captured is True or (isinstance(returned, list) and state in returned)))
                    local.append({'relation': 'configuration_read_finished_before_reconfigure',
                        'event_index': i, 'tasks': [prior, t['name']], 'state': state,
                        'status': 'PROVED_LOCAL' if established else 'UNKNOWN',
                        'basis': 'issue-return field copy' if isinstance(returned, list) and state in returned else 'synthetic capture' if captured is True else 'retain completion wait',
                        'does_not_establish': ['source_reusable', 'target_visible', 'command_complete', 'queue_credit', 'host_visible']})
    for row in bad + gaps: row['next_requirement'] = _remedy(row['rule'])
    status = 'INVALID' if bad else 'UNKNOWN' if gaps else 'VALID_UNDER_CONTRACT'
    data = {'schema': 1, 'domain': DOMAIN, 'status': status,
        'violations': bad, 'obligations': gaps, 'local_relations': local,
        'serial_control': control, 'candidate_validation': result,
        'reference_observation': observation, 'evidence_admission': admission,
        'issue_order': order, 'events': q['events'], 'bindings': q['bindings'], 'allocations': q['allocations'],
        'host_handoff': result.get('host_handoff'), 'original_order_preserved': order == names,
        'compiler_only': True, 'execution_allowed': False, 'hardware_allowed': False,
        'applied_to_IR': False, 'backend_mapping': 'NOT_IMPLEMENTED_FOR_ANALYSIS_DOMAIN',
        'input_fingerprints': identities,
        'summary': 'Prefix obligations only; no transformed C, runtime permission, overlap or performance claim.'}
    return WaitChangeResult(json.dumps(data, sort_keys=True), identities)


def preview_safely(analysis, source, original, addressed, source_identity, builds):
    """Actual-IR integration. Any failure leaves normal kernel_source intact."""
    try:
        from .rv_serial_lowering import check_ir_scope
        from .rv_model_binding import model_inputs
        from .rv_copy_contracts import copy_issue_contract, ISSUE_CONDITIONS
        check_ir_scope(original, addressed, max_iterations=8)
        p, _, ctx = model_inputs(analysis['lifecycle'], analysis['verification_context'], builds)
        ctx['model_execution_conditions'] = deepcopy(ISSUE_CONDITIONS)
        c = copy_issue_contract(p, ctx, builds)
        b = serial_analysis_plan(p)
        ref = {'source': source, 'events': analysis['emission_events'], 'format': 'rv-copy-add-C-v1',
               'producer': {'identity': deepcopy(source_identity), 'input_IR': digest(original.script()),
                            'addressed_IR': digest(addressed.script())}}
        ctx = analysis_context(p, b, ctx, ref)
        evidence = collect_evidence(p, c, ctx, code=ref).as_dict()
        proposals = {'retain_body_waits': deepcopy(b)}
        waits = [i for i,e in enumerate(b['events']) if e['kind']=='wait' and e.get('site')=='body']
        for index in waits[:2]:
            proposals['delete_body_wait_' + str(index)] = propose_change(b, remove_wait=index)
            if index + 3 < len(b['events']):
                proposals['delay_body_wait_' + str(index)] = propose_change(b, move_event=index, before=index+3)
                proposals['configure_before_wait_' + str(index)] = propose_change(b, move_event=index+1, before=index)
        reports = {name: check_wait_change(p,b,q,c,ctx,ref,evidence).as_dict() for name,q in proposals.items()}
        return {'status': 'BODY_WAIT_OBLIGATIONS', 'program': p, 'baseline': b, 'contract': c,
                'context': ctx, 'reference': ref, 'evidence': evidence, 'plans': proposals, 'results': reports,
                'compiler_only': True, 'execution_allowed': False, 'hardware_allowed': False,
                'applied_to_IR': False, 'original_C_fallback': True}
    except Exception as exc:
        return {'status': 'body_wait_analysis_unavailable', 'diagnostics': [type(exc).__name__+': '+str(exc)],
                'compiler_only': True, 'execution_allowed': False, 'applied_to_IR': False,
                'original_C_fallback': True}
