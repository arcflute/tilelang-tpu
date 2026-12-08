# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Unadmitted, compiler-only serial RV lowering; never an executable artifact.

The public plan controls native codegen positions. Native codegen reuses the
addressed IR and original emitters, not a C string insertion/template. No SDK
module is imported. Unbound wait parameters are deliberate proof obligations.
"""
from copy import deepcopy
from dataclasses import dataclass
import json
from .rv_contracts import digest
from .rv_evidence import raw_sha, collect_evidence
from .rv_lifecycle import original_plan
from .rv_plan_verify import verify_plan
from .rv_validation_boundary import kernel_context

GUARD = '#error TILELANG_RV_UNADMITTED_CANDIDATE_DO_NOT_COMPILE\n'
RULE_VERSION = 'rvt-global-unbound-v1'


@dataclass(frozen=True)
class QuarantinedRVCandidate:
    payload: str

    def as_dict(self):
        return json.loads(self.payload)

    def executable_source(self):
        raise PermissionError('unadmitted text is not a compilation or execution artifact')


def wait_rules(scope):
    return {'version': RULE_VERSION, 'scope': deepcopy(scope), 'api_observed': 'rvt_sync_i',
            'coverage_requested': 'all_prior_tasks', 'coverage_admitted': None,
            'tag_rule': None, 'engine_rule': None, 'semantic_provider': None,
            'parameters': [{'tag': f'TILELANG_RV_UNBOUND_TAG_{i}',
                            'engine': f'TILELANG_RV_UNBOUND_ENGINE_{i}'} for i in range(2)],
            'status': 'UNBOUND', 'execution_allowed': False}


def supported_copy(program):
    """Scope gate, not semantic admission; SDK implicit effects remain UNKNOWN."""
    tasks = program['tasks']
    if len(tasks) != 2: raise ValueError('pilot requires two Copy tasks')
    shapes = []
    for t, spaces in zip(tasks, (['GMEM', 'LMEM'], ['LMEM', 'GMEM'])):
        if (t['operation'] != 'tl.tpu.copy' or t['iteration'] or t['unknown'] or
                t['source'].get('execution_condition') != 'finite_unconditional'):
            raise ValueError('only unconditional static Copy N1 is supported')
        if [a['space'] for a in t['accesses']] != spaces or [a['mode'] for a in t['accesses']] != [1, 2]:
            raise ValueError('pilot requires load then store')
        if not t['states']: raise ValueError('missing original descriptor observations')
        if len(t['source'].get('operand_origins', [])) != 2: raise ValueError('two operand origins required')
        for a, meta in zip(t['accesses'], t['source']['operand_origins']):
            shape = meta['logical_shape']
            if (meta['dtype'] != 'float16' or len(shape) != 2 or
                    any(type(x) is not int or x <= 0 for x in shape) or
                    a['may_alias'] or digest(a['region']) != digest([[0, x] for x in shape])):
                raise ValueError('pilot requires noalias, FP16 and a full static rank2 tile')
            shapes.append(shape)
    if any(s != shapes[0] for s in shapes): raise ValueError('shape mismatch')
    load, store = tasks
    if load['accesses'][1] != dict(store['accesses'][0], mode=2):
        raise ValueError('Copy must retain the same local allocation')
    if load['accesses'][0]['storage'] == store['accesses'][1]['storage']:
        raise ValueError('input/output alias outside pilot')
    if len(program['objects']) != 3: raise ValueError('additional storage outside pilot')


def serial_plan(program):
    supported_copy(program)
    plan = original_plan(program)
    events, issued = [], []
    for task in program['tasks']:
        name = task['name']; issued.append(name)
        events.extend([{'kind': 'configure', 'task': name}, {'kind': 'issue', 'task': name},
            {'kind': 'wait', 'rule': 'all', 'covers': list(issued),
             'source': 'unadmitted global completion request',
             'reasons': ['consumer/configuration reuse' if len(issued) == 1 else 'kernel exit drain']}])
    plan['events'] = events
    return plan


def require_current(program, plan, contract, context, validation):
    fresh = verify_plan(program, plan, contract, context)
    if (not validation.is_current(program, plan, contract, context) or
            digest(fresh.as_dict()) != digest(validation.as_dict()) or
            fresh.as_dict()['status'] == 'INVALID'):
        raise ValueError('stale or invalid plan validation')
    supported_copy(program)
    expected = serial_plan(program)
    for key in ('bindings', 'allocations', 'task_sources', 'final_consumers', 'dependencies'):
        if digest(plan[key]) != digest(expected[key]): raise ValueError('pilot binding/order change: ' + key)
    if len(plan['events']) != 6: raise ValueError('pilot event count')
    for event, wanted in zip(plan['events'], expected['events']):
        for key in ('kind', 'task', 'rule', 'covers'):
            if event.get(key) != wanted.get(key): raise ValueError('pilot event structure/order')


def lower_candidate(program, plan, contract, context, validation, reference, evidence, rules, emit):
    """emit is the real addressed-IR codegen extension, supplied by lower()."""
    require_current(program, plan, contract, context, validation)
    if rules != wait_rules(program['scope']): raise ValueError('unreviewed lowering rule/parameters')
    native_events = []
    for index, event in enumerate(plan['events']):
        row = {'kind': event['kind']}
        if event['kind'] == 'wait':
            row.update(rule=rules['version'], **rules['parameters'][index // 3])
        else:
            # Only unexpanded one-to-one origins are accepted by this pilot.
            row['task'] = event['task']
        native_events.append(row)
    emitted = emit(native_events)
    text = str(emitted['source'])
    if not text.startswith(GUARD): raise ValueError('native emitter did not quarantine its output')
    code_identity = {'reference_C': raw_sha(reference['source']), 'candidate_C': raw_sha(text),
                     'rules': digest(rules), 'evidence': digest(evidence), 'producer': digest(reference['producer'])}
    # Reference evidence keeps its original scope. The output has a separate
    # identity in an independent validation context, not a rewritten fact scope.
    final_context = kernel_context(context, code_identity=code_identity, serial_original_storage=True)
    final_validation = verify_plan(program, plan, contract, final_context)
    data = {'schema': 1, 'kind': 'QUARANTINED_RV_DRAFT', 'candidate_source': text,
            'candidate_sha256': raw_sha(text), 'parameters_bound': False,
            'executable': False, 'execution_allowed': False, 'automatic_application_allowed': False,
            'inputs': [digest(x) for x in (program, plan, contract, final_context, reference, evidence, rules)],
            'code_identity': code_identity, 'validation': final_validation.as_dict(),
            'host_handoff': final_validation.as_dict().get('host_handoff'),
            'native_events': [{str(k): str(v) for k, v in e.items()} for e in emitted['events']],
            'unbound': deepcopy(rules['parameters']),
            'meaning': 'native-emitted C-shaped text with unbound waits and unconditional compile rejection'}
    return QuarantinedRVCandidate(json.dumps(data, sort_keys=True)), final_context, final_validation



def lower_bound_model_text(program, plan, contract, context, validation, reference, evidence, rules, emit):
    """Separate model text entry. The old unbound rule/export is unchanged."""
    from .rv_model_binding import validate_bound_rules, MODEL_GUARD
    require_current(program, plan, contract, context, validation)
    validate_bound_rules(rules, program['scope'])
    native_events=[]
    for i,e in enumerate(plan['events']):
        row={'kind':e['kind']}
        if e['kind']=='wait': row.update(rule=rules['version'], **rules['parameters'][i//3])
        else: row['task']=e['task']
        native_events.append(row)
    emitted=emit(native_events);text=str(emitted['source'])
    if not text.startswith(MODEL_GUARD): raise ValueError('missing native private-build guard')
    code_identity={'reference_C':raw_sha(reference['source']), 'candidate_C':raw_sha(text),
                   'rules':digest(rules), 'evidence':digest(evidence), 'producer':digest(reference['producer'])}
    ctx=kernel_context(context,code_identity=code_identity,serial_original_storage=True)
    v=verify_plan(program,plan,contract,ctx)
    data={'schema':1,'kind':'BOUND_MODEL_TEXT','candidate_source':text,'candidate_sha256':raw_sha(text),
          'parameters_bound':True,'executable':False,'execution_allowed':False,'automatic_application_allowed':False,
          'inputs':[digest(x) for x in (program,plan,contract,ctx,reference,evidence,rules)],
          'code_identity':code_identity,'validation':v.as_dict(),'host_handoff':v.as_dict().get('host_handoff'),
          'native_events':[{str(k):str(v) for k,v in e.items()} for e in emitted['events']],
          'unbound':[], 'meaning':'scoped model experiment text; compilation and execution require separate admission'}
    return QuarantinedRVCandidate(json.dumps(data,sort_keys=True)),ctx,v

def check_ir_scope(original, addressed, *, max_iterations=1):
    """Conservative input grammar. Do not silently fold unsupported control."""
    from tvm import tir
    if len(original.functions) != 1 or len(addressed.functions) != 1:
        raise ValueError('one kernel only')
    frames = []
    def literal(n, value): return isinstance(n, tir.IntImm) and int(n.value) == value
    def walk(n):
        if isinstance(n, tir.SeqStmt):
            for s in n.seq: walk(s)
        elif isinstance(n, tir.For):
            if (n.kind not in (tir.ForKind.SERIAL, tir.ForKind.UNROLLED) or n.thread_binding is not None or
                    n.annotations or not literal(n.min, 0) or not isinstance(n.extent, tir.IntImm) or
                    not 1 <= int(n.extent.value) <= max_iterations):
                raise ValueError('pilot requires one static iteration and single core')
            walk(n.body)
        elif isinstance(n, tir.BlockRealize):
            if n.iter_values or not literal(n.predicate, 1): raise ValueError('block bindings/predicate unsupported')
            walk(n.block)
        elif isinstance(n, tir.Block):
            if n.iter_vars or n.init is not None or n.match_buffers: raise ValueError('block semantics unsupported')
            attrs = {str(k): v for k, v in n.annotations.items()}
            if attrs:
                if set(attrs) != {'tilelang.is_cpu_kernel_frame'} or not literal(attrs['tilelang.is_cpu_kernel_frame'], 1):
                    raise ValueError('unknown block annotation')
                frames.append(n)
            walk(n.body)
        elif isinstance(n, tir.Evaluate):
            v = n.value
            if not (isinstance(v, tir.Call) and str(v.op.name) == 'tir.call_extern' and
                    str(v.args[0].value) == 'tl.tpu.copy'):
                raise ValueError('non-Copy statement')
        else: raise ValueError('unhandled input statement: ' + type(n).__name__)
    f = next(iter(original.functions.values()))
    if not f.attrs.get('tir.noalias', False): raise ValueError('explicit input noalias contract required')
    walk(f.body)
    if len(frames) != 1: raise ValueError('one CPU kernel frame required')


def preview_safely(analysis, reference_source, original, addressed, target, source_identity=None):
    """Diagnostic-only side channel. Normal kernel_source is never assigned."""
    try:
        if str(target.attrs.get('mcpu')) != 'bm1690e':
            raise ValueError('lowering pilot only supports the bm1690e RV target')
        check_ir_scope(original, addressed)
        import tvm
        from .rv_lowering_check import check_candidate
        p, c, ctx = (analysis[k] for k in ('lifecycle', 'capability_contract', 'verification_context'))
        q = serial_plan(p)
        reference = {'source': reference_source, 'events': analysis['emission_events'], 'format': 'rv-copy-add-C-v1',
                     'producer': {'identity': deepcopy(source_identity),
                                  'addressed_IR': digest(addressed.script()), 'input_IR': digest(original.script())}}
        evidence = collect_evidence(p, c, ctx, code=reference).as_dict()
        rules = wait_rules(p['scope'])
        ctx = kernel_context(ctx, code_identity={'reference_C': raw_sha(reference_source)}, serial_original_storage=True)
        v = verify_plan(p, q, c, ctx)
        emit = tvm._ffi.get_global_func('target.describe.tilelang_rv_lowering_draft')
        candidate, ctx, v = lower_candidate(p, q, c, ctx, v, reference, evidence, rules,
                                            lambda events: emit(addressed, target, events))
        checked = check_candidate(p, q, c, ctx, v, reference, evidence, rules, candidate)
        return {'status': 'UNADMITTED_LOWERING_DRAFT', 'compiler_only': True, 'applied_to_IR': False,
                'execution_allowed': False, 'original_C_fallback': True, 'plan': q, 'context': ctx,
                'reference': reference, 'evidence': evidence, 'rules': rules,
                'candidate': candidate.as_dict(), 'check': checked}
    except Exception as exc:
        return {'status': 'lowering_not_available', 'compiler_only': True, 'applied_to_IR': False,
                'execution_allowed': False, 'original_C_fallback': True,
                'diagnostics': [type(exc).__name__ + ': ' + str(exc)]}


def preview_model_text_safely(analysis, source, original, addressed, target, source_identity, builds):
    """Actual compile-chain diagnostic. Never selects SDK build/runtime paths."""
    try:
        import tvm
        from .rv_model_binding import model_inputs, bound_rules
        from .rv_lowering_check import check_candidate
        check_ir_scope(original,addressed)
        p,c,ctx=model_inputs(analysis['lifecycle'],analysis['verification_context'],builds)
        q=serial_plan(p)
        reference={'source':source,'events':analysis['emission_events'],'format':'rv-copy-add-C-v1',
                   'producer':{'identity':deepcopy(source_identity),'addressed_IR':digest(addressed.script()),
                               'input_IR':digest(original.script()),'original_scope':deepcopy(analysis['lifecycle']['scope'])}}
        evidence=collect_evidence(p,c,ctx,code=reference).as_dict()
        rules=bound_rules(p['scope'],builds)
        ctx=kernel_context(ctx,code_identity={'reference_C':raw_sha(source)},serial_original_storage=True)
        v=verify_plan(p,q,c,ctx)
        emit=tvm._ffi.get_global_func('target.describe.tilelang_rv_model_bound_text')
        candidate,ctx,v=lower_bound_model_text(p,q,c,ctx,v,reference,evidence,rules,
                                              lambda events:emit(addressed,target,events))
        checked=check_candidate(p,q,c,ctx,v,reference,evidence,rules,candidate)
        return {'status':'BOUND_MODEL_TEXT','program':p,'contract':c,'context':ctx,'plan':q,
                'reference':reference,'evidence':evidence,'rules':rules,'candidate':candidate.as_dict(),'check':checked,
                'compiler_only':True,'execution_allowed':False,'hardware_allowed':False,'original_C_fallback':True}
    except Exception as exc:
        return {'status':'lowering_not_available','execution_allowed':False,'original_C_fallback':True,
                'diagnostics':[type(exc).__name__+': '+str(exc)]}
