# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Pure identity/budget checks for an explicitly authorized isolated experiment.

No runtime imports, launch helpers, model loading or hardware authorization.
This grants a bounded experiment under recorded conditions, never universal
completion semantics. A private runner must verify live isolation before load.
"""
from dataclasses import dataclass
import json
import re
from .rv_contracts import digest


def _reject_analysis_only(inputs):
    """Diagnostic contracts cannot be repackaged as experiment inspection."""
    if isinstance(inputs, dict):
        if inputs.get('analysis_only') is True or 'wait_change_domain' in inputs:
            raise PermissionError('body-wait analysis has no experiment permission')
        for value in inputs.values(): _reject_analysis_only(value)
    elif isinstance(inputs, (tuple, list)):
        for value in inputs: _reject_analysis_only(value)
from .rv_model_binding import check_builds, validate_bound_rules

ENTRY_RULE = 'sdk-model-file-async-copy-event-v1'
ENTRY_UPPER_BOUND = 7  # Includes four internal polls and two module control messages.

REQUIRED_IDENTITIES = {'candidate','reference','rules','plan','program','context','evidence',
                       'harness','supervisor','model_library','cpu_compiler','toolchain','inputs','isolation_policy'}
REQUIRED_ISOLATION = {'private_tmp','private_ipc','private_network','private_pid','private_devices',
                      'readonly_sdk','readonly_project','child_inherits','no_board_runtime',
                      'atomic_model_enabled','single_worker','bounded_timeout'}


@dataclass(frozen=True)
class ModelExperimentPermit:
    payload: str

    def as_dict(self): return json.loads(self.payload)

    def is_current(self, request):
        return self.as_dict()['request_digest']==digest(request)


def authorize_model_experiment(request, *, inspected_candidate, inspection_args):
    """Called only by the explicit operator-approved private experiment entry.

    A caller cannot promote UNKNOWN to semantic VALID or switch domains through
    this API. The checked kernel remains UNKNOWN when facts are incomplete.
    Live isolation proof and binary identities are independent runner inputs.
    """
    _reject_analysis_only(inspection_args)
    from .rv_lowering_check import check_candidate
    check_builds(request.get('builds'))
    if request.get('domain') != 'isolated_cmodel' or request.get('hardware_allowed') is not False:
        raise PermissionError('experiment permit cannot authorize hardware')
    fresh=check_candidate(*inspection_args)
    if digest(fresh) != digest(inspected_candidate) or fresh.get('structure')!='MATCHED_BOUND_MODEL_TEXT' or fresh['status']=='INVALID':
        raise PermissionError('invalid/stale actual-C inspection')
    p,q,c,ctx,_,ref,evidence,rules,d=inspection_args
    validate_bound_rules(rules,p['scope'])
    if p['scope']['runtime_mode']!='cmodel': raise PermissionError('model scope required')
    ids=request.get('identities',{})
    if set(ids)!=REQUIRED_IDENTITIES or any(not re.fullmatch('[0-9a-f]{64}',str(v)) for v in ids.values()):
        raise PermissionError('missing exact experiment identities')
    data=d.as_dict() if hasattr(d,'as_dict') else d
    expected={'candidate':data['candidate_sha256'],'reference':data['code_identity']['reference_C'],
              'rules':digest(rules),'plan':digest(q),'program':digest(p),'context':digest(ctx),'evidence':digest(evidence)}
    if any(ids[k]!=v for k,v in expected.items()): raise PermissionError('experiment scope changed')
    if request.get('isolation') != {k:True for k in REQUIRED_ISOLATION}:
        raise PermissionError('live isolation conditions missing')
    budget=request.get('budget',{})
    upper=budget.get('entry_upper_bound');remaining=budget.get('remaining')
    if (type(upper) is not int or type(remaining) is not int or
            upper != ENTRY_UPPER_BOUND or not upper<=remaining<=8 or
            budget.get('entry_rule') != ENTRY_RULE or budget.get('scope')!='whole_entry_including_hidden_submissions'):
        raise PermissionError('unknown or exhausted complete-entry budget')
    if request.get('explicit_model_authorization') is not True:
        raise PermissionError('experiment requires independent operator authorization')
    return ModelExperimentPermit(json.dumps({'request_digest':digest(request),
        'kernel_semantics':fresh['kernel_validation'],'full_chain_ready':False,'hardware_allowed':False,
        'model_experiment_allowed':True,'entry_upper_bound':upper,
        'conditions':'limited isolated observation; host readback and numerical checks remain required'},sort_keys=True))


def require_current_permission(permit, request):
    if not isinstance(permit,ModelExperimentPermit) or not permit.is_current(request):
        raise PermissionError('stale model experiment permission')
    if request.get('domain')!='isolated_cmodel' or request.get('hardware_allowed') is not False:
        raise PermissionError('domain changed')


@dataclass(frozen=True)
class ModelBatchBudget:
    """Independent operator input. A candidate/request cannot edit this value.

    This is not a security credential. The private runner owns authorization,
    persistent reservation and live checks; compiler candidates own none of them.
    Old authorize_model_experiment retains its original eight-unit bound.
    """
    payload: str

    def as_dict(self): return json.loads(self.payload)


def model_batch_budget(batch_id, matrix, *, entries, kernels, units):
    if (not isinstance(batch_id,str) or not batch_id or
            any(type(x) is not int or x<=0 for x in (entries,kernels,units)) or
            not isinstance(matrix,list) or len(matrix)>min(entries,kernels) or
            len(matrix)*ENTRY_UPPER_BOUND>units):
        raise ValueError('invalid independently authorized batch bounds')
    ids=[x.get('run_id') for x in matrix]
    if len(set(ids))!=len(ids) or any(not isinstance(x,str) or not x for x in ids):
        raise ValueError('unique matrix run IDs required')
    if any(x.get('role') not in ('R','C') for x in matrix): raise ValueError('matrix R/C role required')
    return ModelBatchBudget(json.dumps({'schema':1,'batch_id':batch_id,'matrix':matrix,
        'entry_limit':entries,'kernel_limit':kernels,'unit_limit':units,
        'entry_rule':ENTRY_RULE,'entry_upper_bound':ENTRY_UPPER_BOUND},sort_keys=True))


@dataclass(frozen=True)
class ModelCasePermit:
    payload: str

    def as_dict(self): return json.loads(self.payload)


def authorize_model_case(request, *, batch, inspected, inspection_args):
    """Separate normal-reference and loop-candidate inspection, same host recipe."""
    _reject_analysis_only(inspection_args)
    from .rv_loop_check import check_loop_candidate, check_reference
    from .rv_evidence import raw_sha
    from .rv_lifecycle import original_plan
    from .rv_model_binding import _rv_target
    if not isinstance(batch,ModelBatchBudget): raise PermissionError('independent batch required')
    b=batch.as_dict();budget=request.get('budget',{})
    if (b.get('entry_rule')!=ENTRY_RULE or b.get('entry_upper_bound')!=ENTRY_UPPER_BOUND or
            b.get('schema')!=1):
        raise PermissionError('unreviewed batch entry recipe')
    if budget.get('batch_digest')!=digest(b) or budget.get('entry_rule')!=ENTRY_RULE:
        raise PermissionError('candidate cannot alter batch authorization')
    for name,limit,cost in [('reserved_entries',b['entry_limit'],1),
                           ('reserved_kernels',b['kernel_limit'],1),('reserved_units',b['unit_limit'],ENTRY_UPPER_BOUND)]:
        used=budget.get(name)
        if type(used) is not int or used<0 or used+cost>limit: raise PermissionError('exhausted complete-entry budget')
    index=budget['reserved_entries']
    if budget['reserved_kernels']!=index or budget['reserved_units']!=index*ENTRY_UPPER_BOUND:
        raise PermissionError('inconsistent whole-entry reservation snapshot')
    if index>=len(b['matrix']) or request.get('case')!=b['matrix'][index]:
        raise PermissionError('fixed matrix/order/role mismatch')
    check_builds(request.get('builds'))
    if (request.get('domain')!='isolated_cmodel' or request.get('hardware_allowed') is not False or
            request.get('explicit_model_authorization') is not True or
            request.get('isolation')!={k:True for k in REQUIRED_ISOLATION}):
        raise PermissionError('explicit model isolation authorization required')
    from .rv_model_contracts import CONDITIONS
    if request.get('model_conditions')!=dict(CONDITIONS): raise PermissionError('model execution mode changed')
    ids=request.get('identities',{})
    if set(ids)!=REQUIRED_IDENTITIES or any(not re.fullmatch('[0-9a-f]{64}',str(v)) for v in ids.values()):
        raise PermissionError('complete identity set required')
    if request['case']['role']=='C':
        fresh=check_loop_candidate(*inspection_args)
        p,q,c,ctx,_,ref,ev,rules,d=inspection_args
        data=d.as_dict() if hasattr(d,'as_dict') else d
        expected={'candidate':data['candidate_sha256'],'reference':raw_sha(ref['source']),
                  'program':digest(p),'plan':digest(q),'context':digest(ctx),'rules':digest(rules),'evidence':digest(ev)}
        structure='MATCHED_BOUND_MODEL_LOOP_TEXT'
        semantics=fresh.get('kernel_validation','UNKNOWN')
    else:
        p,ref=inspection_args
        fresh=check_reference(p,ref)
        expected={'candidate':raw_sha(ref['source']),'reference':raw_sha(ref['source']),
                  'program':digest(p),'plan':digest(original_plan(p)),'context':digest(p['scope']),
                  'rules':raw_sha('normal-rv-codegen-v1'),'evidence':digest(ref['producer'])}
        structure='MATCHED_NORMAL_REFERENCE';semantics='NORMAL_REFERENCE_OBSERVATION_ONLY'
    if (digest(fresh)!=digest(inspected) or fresh['structure']!=structure or fresh['status']=='INVALID' or
            any(ids[k]!=v for k,v in expected.items())):
        raise PermissionError('R/C source or actual inspection mismatch')
    if (p['scope']['runtime_mode']!='cmodel' or not _rv_target(p['scope']['target']) or
            p['scope']['sdk_id']!='reviewed-model-builds-sha256:'+digest(request['builds'])):
        raise PermissionError('model-only code scope mismatch')
    from .rv_loop_lowering import copy_loop_geometry
    geometry=copy_loop_geometry(p)
    if (request['case'].get('N')!=geometry['iterations'] or
            request['case'].get('width')!=geometry['tile_width']):
        raise PermissionError('matrix shape does not match the compiled program')
    return ModelCasePermit(json.dumps({'request_digest':digest(request),'batch_digest':digest(b),
        'case':request['case'],'entry_upper_bound':ENTRY_UPPER_BOUND,'model_experiment_allowed':True,
        'hardware_allowed':False,'full_chain_ready':False,'kernel_semantics':semantics},sort_keys=True))


def require_current_case_permission(permit,request,batch):
    if (not isinstance(permit,ModelCasePermit) or not isinstance(batch,ModelBatchBudget) or
            permit.as_dict()['request_digest']!=digest(request) or
            permit.as_dict()['batch_digest']!=digest(batch.as_dict()) or
            request.get('domain')!='isolated_cmodel' or request.get('hardware_allowed') is not False):
        raise PermissionError('stale batch/case permission')


@dataclass(frozen=True)
class WaitComparisonBudget:
    payload: str
    def as_dict(self): return json.loads(self.payload)


def wait_comparison_budget(batch_id, matrix, *, entries, kernels, units):
    """New C0/C1 authorization domain. Historical R/C limits are unchanged."""
    if (not isinstance(matrix, list) or not matrix or
            any(not isinstance(x, dict) for x in matrix) or
            any(type(x) is not int or x <= 0 for x in (entries, kernels, units))):
        raise ValueError('finite nonempty comparison matrix and integer bounds required')
    if any(x.get('role') not in ('C0','C1') for x in matrix):
        raise ValueError('only complete-wait C0 versus elided C1 comparison')
    if entries>8 or kernels>8 or units>56:raise ValueError('comparison ceiling exceeded')
    # Reuse arithmetic/schema validation only; never disguise C0 as normal R.
    temporary=[dict(x,role='C') for x in matrix]
    b=model_batch_budget(batch_id,temporary,entries=entries,kernels=kernels,units=units).as_dict()
    b.update(matrix=matrix,comparison='copy-tail-wait-elision-v1')
    return WaitComparisonBudget(json.dumps(b,sort_keys=True))


@dataclass(frozen=True)
class WaitComparisonPermit:
    payload: str
    def as_dict(self): return json.loads(self.payload)


def authorize_wait_comparison(request, *, batch, inspected, inspection_args):
    _reject_analysis_only(inspection_args)
    from .rv_wait_elision_check import check_wait_elision, _control, _rights
    from .rv_loop_lowering import copy_loop_geometry
    from .rv_model_contracts import CONDITIONS
    from .rv_evidence import raw_sha
    if not isinstance(batch,WaitComparisonBudget):raise PermissionError('separate C0/C1 batch required')
    b=batch.as_dict();budget=request.get('budget',{});i=budget.get('reserved_entries')
    try:
        expected=wait_comparison_budget(b['batch_id'],b['matrix'],entries=b['entry_limit'],kernels=b['kernel_limit'],units=b['unit_limit'])
        # Persistence may change JSON indentation/key order, not authorization.
        # Canonical digest also distinguishes JSON booleans from integer bounds.
        if digest(expected.as_dict())!=digest(b):raise ValueError('batch recipe changed')
        if (any(type(budget.get(k)) is not int for k in
                ('reserved_entries', 'reserved_kernels', 'reserved_units')) or
                i<0 or i>=len(b['matrix']) or budget.get('reserved_kernels')!=i or
                budget.get('reserved_units')!=7*i or i+1>b['entry_limit'] or i+1>b['kernel_limit'] or
                7*(i+1)>b['unit_limit'] or budget.get('entry_rule')!=ENTRY_RULE or
                budget.get('batch_digest')!=digest(b) or request.get('case')!=b['matrix'][i]):
            raise ValueError('matrix/complete-entry budget mismatch')
        check_builds(request.get('builds'))
        if (request.get('domain')!='isolated_cmodel' or request.get('hardware_allowed') is not False or
                request.get('explicit_model_authorization') is not True or
                request.get('model_conditions')!=dict(CONDITIONS) or
                request.get('isolation')!={k:True for k in REQUIRED_ISOLATION}):
            raise ValueError('model isolation/mode mismatch')
        ids=request.get('identities',{})
        if set(ids)!=REQUIRED_IDENTITIES or any(not re.fullmatch('[0-9a-f]{64}',str(v)) for v in ids.values()):
            raise ValueError('missing exact identities')
        if request['case']['role']=='C0':
            (base,)=inspection_args;fresh,_=_control(base);_rights(base)
            p,q,c,ctx=[base[k] for k in ('program','plan','contract','context')]
            source=base['candidate']['candidate_source'];rules=base['rules'];ev=base['relative_input_evidence']
            structure='MATCHED_BOUND_MODEL_LOOP_TEXT'
        else:
            fresh=check_wait_elision(*inspection_args)
            base,q,ctx,ev,_,rules,d=inspection_args;p=base['program']
            source=(d.as_dict() if hasattr(d,'as_dict') else d)['candidate_source']
            if fresh.get('local_proof',{}).get('status')!='PROVED_RELATIVE_MODEL':raise ValueError('no local proof')
            structure='MATCHED_WAIT_ELIDED_MODEL_TEXT'
        if digest(fresh)!=digest(inspected) or fresh['status']=='INVALID' or fresh['structure']!=structure:
            raise ValueError('changed C0/C1 structural inspection')
        identities={'candidate':raw_sha(source),'reference':raw_sha(base['reference']['source']),
            'program':digest(p),'plan':digest(q),'context':digest(ctx),'rules':digest(rules),'evidence':digest(ev)}
        if any(ids[k]!=v for k,v in identities.items()):raise ValueError('wrong C0/C1 artifact or evidence')
        g=copy_loop_geometry(p)
        if request['case']['N']!=g['iterations'] or request['case']['width']!=g['tile_width']:
            raise ValueError('matrix/compiled shape mismatch')
    except (ValueError,KeyError,TypeError,IndexError) as exc:
        raise PermissionError(str(exc)) from exc
    return WaitComparisonPermit(json.dumps({'request_digest':digest(request),'batch_digest':digest(b),
        'case':request['case'],'model_experiment_allowed':True,'hardware_allowed':False,
        'full_chain_ready':False,'entry_upper_bound':7,'kernel_semantics':fresh.get('kernel_validation','UNKNOWN')},sort_keys=True))


def require_current_wait_permission(permit,request,batch):
    if (not isinstance(permit,WaitComparisonPermit) or not isinstance(batch,WaitComparisonBudget) or
            permit.as_dict()['request_digest']!=digest(request) or
            permit.as_dict()['batch_digest']!=digest(batch.as_dict()) or
            request.get('domain')!='isolated_cmodel' or request.get('hardware_allowed') is not False):
        raise PermissionError('stale C0/C1 comparison permission')
