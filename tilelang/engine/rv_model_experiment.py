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
