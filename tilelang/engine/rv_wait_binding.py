# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""A fixed conditional model wait theorem, not a new plan/provider permission.

Runtime predicates remain unverified by CPU compilation. No caller assertion can
instantiate them. The rule never enters known(), the real provider, or a permit.
"""
from copy import deepcopy
from .rv_contracts import digest
from .rv_model_binding import check_builds, model_inputs

RULE = 'rv-model-prefix-wait-v1'
KIND = 'RV_SHADOW_CONDITIONAL_MODEL_WAIT_TEXT_V1'
GUARD = '#error TILELANG_RV_CONDITIONAL_MODEL_WAIT_DO_NOT_COMPILE\n'
CONDITIONS = (
    ('normal_submission', 'Atomic execution enabled, profiling diversion disabled, DUMP_CMD absent, queue open.'),
    ('preserved_command', 'Selected storer/checker preserve the data descriptor, targets and dispatch; no retained interfering access.'),
    ('stable_objects', 'Same live F, current-core selection, execution engine and port across issue and wait.'),
    ('coherent_period', 'Submission targets and completion prefix share a coherent initial base; no reset threshold, wrap or intervening reset.'),
    ('relevant_producers', 'All writers/submissions affecting these targets are accounted for; no delayed enqueue beyond normal issue return.'),
    ('valid_model_memory', 'Legal live model backing; data path returns normally, with no concurrent interfering memory mutation or interposition.'),
    ('auxiliary_relation', 'Auxiliary wait and thread/shared-owner cleanup preserve the above objects and completed data relation.'),
)


def reviewed_rule(scope, builds):
    """Immutable implementation deduction selected by exact build AND scope."""
    from .rv_model_binding import _rv_target
    check_builds(builds)
    if (scope.get('programming_model') != 'rv' or scope.get('runtime_mode') != 'cmodel'
            or not _rv_target(scope.get('target'))
            or scope.get('sdk_id') != 'reviewed-model-builds-sha256:' + digest(builds)):
        raise ValueError('model wait domain/build scope')
    from pathlib import Path
    from hashlib import sha256
    dependencies=('rv_wait_binding.py','rv_wait_binding_check.py','rv_model_binding.py',
                  'rv_contracts.py','rv_plan_verify.py','rv_lifecycle.py','rv_evidence.py',
                  'rv_shadow_check.py','rv_shadow_schedule_check.py','rv_c_observation.py',
                  'rv_storage_requirements.py','tpu_rv_effects.py','lower.py')
    basis={name:sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in dependencies}
    return {'version': RULE, 'scope': deepcopy(scope), 'builds': deepcopy(builds), 'source_basis':basis,
            'kind': 'conditional_implementation_theorem', 'api': 'rvt_sync_i',
            'parameters': {'tag': 0, 'engine': 0},
            'parameter_basis': 'matched model ignores tag; engine 0 waits both snapshots and auxiliary poll; no board meaning',
            'prefix_basis': 'normal full Copy issues one 96-byte GDMA data descriptor; storer success alone is not enqueue',
            'period_basis': 'symbolic coherent no-reset period, not an SDK epoch field or observed task IDs',
            'completion_basis': 'queue consumer -> execute_command -> global_dma normal return -> mutex completion publication -> wait/join',
            'conditions': [{'id': k, 'predicate': v, 'established': 'UNKNOWN'} for k,v in CONDITIONS],
            'rights_if_conditions_hold': {k: 'EVIDENCE_SUPPORTED' for k in (
                'execution_complete', 'source_reusable', 'target_reusable',
                'configuration_reusable_after_completion', 'device_visible_in_same_model_memory')},
            'ungranted': ['host_visible', 'configuration_capture_at_issue', 'command_credits',
                          'all_implicit_effects', 'board_semantics'],
            'instantiated_rights': [], 'entry_conditions_status': 'UNKNOWN',
            'execution_allowed': False}


def real_observation(analysis, shadow, builds):
    """Retain original dependencies/order; copy only the candidate being tested.

All semantic rights come from a new UNKNOWN real contract. Used allocation
geometry comes from this native output, including its conservative envelope.
"""
    from .rv_lifecycle import original_plan
    p,c,ctx = model_inputs(analysis['lifecycle'], analysis['verification_context'], builds)
    q = original_plan(p)
    candidate = shadow['rebound_plan']
    q['bindings'] = deepcopy(candidate['bindings'])
    q['allocations'] = deepcopy(candidate['allocations'])
    for bid,a in q['allocations'].items():
        if a['space'] == 'LMEM':
            # Even unused entries must not retain synthetic precision.
            original = next(x['native'] for t in p['tasks'] for x in t['accesses']
                            if x['storage'] == a['object'] and x['space'] == 'LMEM')
            a['native'] = deepcopy(shadow['actual_native_by_binding'].get(bid, original))
    q['events'] = [{k: deepcopy(e[k]) for k in (
        ('kind','task') if e['kind'] != 'wait' else ('kind','rule','covers','coverage_model'))}
        for e in candidate['events']]
    return {'program':p, 'plan':q, 'contract':c, 'context':ctx}


def preview_safely(analysis, before, target, spec, shadow, builds, source_identity):
    """Only called explicitly after live M22/M23/M24 consumption in lower()."""
    out = {'kind': KIND, 'status':'WAIT_BINDING_REJECTED', 'SDK_wait_binding':'UNBOUND',
           'production_schedule_applied':False, 'real_backend_admission':'UNKNOWN',
           'execution_allowed':False, 'board_allowed':False, 'automatic_application_allowed':False,
           'H':0, 'counts':{'requests':0,'native_texts':0,'independent_C_checks':0}, 'diagnostics':[]}
    try:
        import tvm
        from . import rv_wait_binding_check as check
        from . import rv_shadow_schedule as events
        from . import rv_shadow_schedule_check as schedule_check
        from . import rv_shadow_check as storage_check
        from .rv_storage_requirements import check_storage_requirements
        from .tpu_rv_effects import explain
        from .rv_plan_verify import verify_plan
        from .rv_validation_boundary import kernel_context
        if shadow.get('kind') != 'RV_SHADOW_SCHEDULE_TEXT_UNBOUND_V1' or any(
                t['operation'] != 'tl.tpu.copy' for t in analysis['lifecycle']['tasks']):
            raise ValueError('conditional model mapping requires original Copy-only Shadow')
        check_builds(builds)
        # Inspect the already-loaded compiler handles; never load a runtime to
        # establish identity, and never trust a caller-supplied library hash.
        from pathlib import Path
        from hashlib import sha256
        import tilelang
        from tvm._ffi import base as ffi_base
        loaded={}
        for key,handle in (('compiler',tilelang._LIB),('tvm',ffi_base._LIB)):
            path=Path(handle._name).resolve()
            loaded[key+'_library']=str(path)
            loaded[key+'_sha256']=sha256(path.read_bytes()).hexdigest()
        if not source_identity or any(source_identity.get(k)!=v for k,v in loaded.items()):
            raise ValueError('caller identity differs from loaded CPU compiler/TVM')
        out['loaded_CPU_identity']=loaded
        if shadow.get('status') != 'SHADOW_SCHEDULE_OBSERVED':
            raise ValueError('live event/storage generation required')
        p,q,c,ctx = (spec[k] for k in ('program','plan','contract','context'))
        req = check_storage_requirements(p,q,c,ctx,analysis['allocation_use_index'],
                                        analysis['lifecycle'],spec['requirements'])
        if req['structural_status'] != 'MATCHED_REQUIREMENTS':
            raise ValueError('current request/index mismatch')
        base=tvm.ir.load_json(shadow['storage_reference']['shadow_before_address'])
        live,_,_=storage_check.check_ir(before,base,analysis['lifecycle'],analysis['allocation_use_index'],
                                       spec['requirements'],shadow['storage_reference']['provenance'])
        if live['status']=='INVALID':raise ValueError('current source module relation')
        from .phase import AssignTPUAddresses
        scheduled=tvm.ir.load_json(shadow['schedule_before_address'])
        if digest(shadow['schedule_before_address'])!=shadow['scheduled_facts']['IR_digest']:
            raise ValueError('serialized pre-allocation IR changed')
        # Re-run the existing allocator to preserve actual Var/GlobalVar
        # identity across the two modules; never join separately loaded Vars
        # by display name. Replay is still validated by the native allocator.
        with tvm.transform.PassContext(config={'tl.AddressAssignEmitProblem':True,
                'tl.AddressAssignPolicy':'replay',
                'tl.AddressAssignReplayAddresses':','.join(map(str,shadow['actual_addresses']))}):
            assigned=AssignTPUAddresses(scheduled,target)
        actual=schedule_check.read_schedule(assigned,shadow['reference_facts'],p)
        from .rv_mapping_types import wire_equal
        saved=shadow['allocated_facts']
        if (digest(shadow['schedule_after_address'])!=saved['IR_digest'] or
                not wire_equal({k:v for k,v in actual.items() if k!='IR_digest'},
                               {k:v for k,v in saved.items() if k!='IR_digest'})):
            raise ValueError('serialized IR or live node facts changed')
        # TVM JSON round trips may change serialization indices. Bind the new
        # live module only after checking both original text and all node facts.
        live_binding=deepcopy(shadow['allocated_event_binding'])
        live_binding['IR_digest']=actual['IR_digest']
        relation=schedule_check.check_relation(shadow['reference_facts'],actual,p,shadow['rebound_plan'],c,ctx,
                                               live_binding)
        out['live_event_binding']=live_binding
        out['live_after_address']=tvm.ir.save_json(assigned)
        out['live_before_address']=tvm.ir.save_json(scheduled)
        out['counts']['addresses_rechecked']=1
        out['live_relation_check']=relation
        out['live_allocated_facts']=actual
        if relation['status']!='VALID_UNDER_CONTRACT':raise ValueError('live event relation changed')
        native=storage_check.check_native(assigned,live['slot_to_owner'],shadow['allocation_limits'])
        if native['status']=='INVALID' or native['actual_addresses']!=shadow['actual_addresses']:
            raise ValueError('live allocation changed')
        observation=real_observation(analysis,shadow,builds)
        rule=reviewed_rule(observation['program']['scope'],builds)
        out.update(real_observation=observation,rule=rule,source_identity=deepcopy(source_identity))
        out['binding_check']=check.check_binding(analysis,spec,shadow,observation,rule,source_identity)
        if out['binding_check']['status']=='INVALID':raise ValueError('independent real-source relation rejected')
        out['counts']['requests']=1
        rp,rq,rc,rx=(observation[k] for k in ('program','plan','contract','context'))
        out['real_plan_check']=verify_plan(rp,rq,rc,rx).as_dict()
        out['kernel_exit_check']=verify_plan(rp,rq,rc,kernel_context(rx,
            code_identity={'source':digest(rp),'plan':digest(rq)})).as_dict()
        if 'INVALID' in (out['real_plan_check']['status'],out['kernel_exit_check']['status']):
            out['real_backend_admission']='INVALID'
            raise ValueError('known real plan/exit violation; conditional wait support cannot override it')
        descriptor=events.native_events(p,shadow['rebound_plan'])
        generated=tvm._ffi.get_global_func('target.describe.tilelang_rv_conditional_model_wait')(
            assigned,target,tvm.runtime.convert(descriptor),
            tvm.runtime.convert(events.source_calls(assigned,actual,p)),RULE)
        source=str(generated['source']);out['counts']['native_texts']=1
        from .rv_evidence import raw_sha
        scope={**analysis['lifecycle']['scope'],'code_id':'generated-C-sha256:'+raw_sha(source)}
        observed=explain(scheduled,assigned,generated['events'],scheduled,scope)
        code={'source':source,'events':observed['emission_events'],'format':'rv-copy-add-C-v1'}
        out.update(bound_source=source,bound_analysis=observed)
        out['C_check']=check.check_c(observed['lifecycle'],code,actual['source_tasks'],shadow['rebound_plan'],
                                    shadow['storage_reference']['shadow_source'],rule)
        if out['C_check']['status']=='INVALID':raise ValueError('actual conditional wait C rejected')
        out['counts']['independent_C_checks']=1
        out.update(status='CONDITIONAL_MODEL_WAIT_OBSERVED',SDK_wait_binding='CONDITIONAL_MODEL_ONLY',
                   host_status='UNKNOWN',condition_instance_status='UNKNOWN',
                   concrete_body_waits=len(out['C_check']['waits']),wrapper_SDK_calls=1)
        # This diagnostic establishes no runtime fact and cannot alter the
        # existing conditional text, provider or admission result.
        try:
            from .rv_counter_period import diagnose_period, check_diagnostic
            reference = shadow['storage_reference']['shadow_source']
            period = diagnose_period(out, reference)
            if period.get('scope') == 'FIRST_N2_ENTRY_NOT_INSTANTIATED':
                period['independent_check'] = check_diagnostic(out, reference, period)
                if period['independent_check']['status'] == 'INVALID':
                    period['status'] = 'INVALID'
                    period['violations'].extend(period['independent_check']['violations'])
            out['counter_period'] = period
        except Exception as exc:
            out['counter_period'] = {'status': 'UNKNOWN', 'coherent_period': 'UNKNOWN',
                                     'diagnostics': [type(exc).__name__ + ': ' + str(exc)],
                                     'execution_allowed': False}
    except Exception as exc:
        out['diagnostics'].append(type(exc).__name__+': '+str(exc))
    return deepcopy(out)
