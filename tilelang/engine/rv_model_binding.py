# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Narrow model-only parameter binding, distinct from semantic admission.

Opaque build identities select a reviewed experimental recipe. They neither
prove ISA compatibility nor grant a hardware completion fact. Source material
and deployment paths belong in the operator's private evidence bundle.
"""
from copy import deepcopy
from dataclasses import dataclass
import json
import re
from .rv_contracts import digest, unknown_contract

MODEL_RULE = 'rvt-model-serial-copy-v1'
MODEL_GUARD = ('#ifndef TILELANG_RV_EXPLICIT_PRIVATE_BUILD\n'
               '#error TILELANG_RV_BOUND_TEXT_REQUIRES_PRIVATE_BUILD_ADMISSION\n'
               '#endif\n')
# No fallback by filename, API name, SDK version string, or caller's "proven".
_REVIEWED_BUILD_ITEMS = (
    ('engine', '7a0e7478a0865356383fd831d38de9aa02682a9abbdd6e64012a7b8d09085543'),
    ('runtime', '4fbeb78550932cc66b14b490198191dd5c1a964153356b17d90e35986ed8a516'),
    ('daemon', '5bac1832df146431b81413a3e04502246505171707ffb37f189cf636bd4fb442'),
    ('scalar', '241410ad47e43e5b4de3bd86ce7775adf94152063638ab5a31c537b1fbe687e9'),
)
REVIEWED_BUILDS = dict(_REVIEWED_BUILD_ITEMS)


def check_builds(builds):
    if builds != dict(_REVIEWED_BUILD_ITEMS):
        raise ValueError('unreviewed model build identity; no hardware/model substitution')


def _rv_target(target):
    tokens = str(target).split()
    cpus = [x for x in tokens if x.startswith('-mcpu=')]
    models = [x for x in tokens if x.startswith('-tpu-programming-model=')]
    return bool(tokens and tokens[0] == 'tpu' and cpus == ['-mcpu=bm1690e'] and
                models in ([], ['-tpu-programming-model=rv']))


def model_inputs(program, context, builds):
    """Bind a NEW analysis identity, retain the reference scope as provenance.

    No operation or resource value changes; all unknown semantic facts remain.
    """
    check_builds(builds)
    scope = program['scope']
    if (scope['programming_model'] != 'rv' or scope['runtime_mode'] != 'cmodel' or
            not _rv_target(scope['target']) or context['domain'] != 'real'):
        raise ValueError('only the reviewed RV model domain is supported')
    p, ctx = deepcopy(program), deepcopy(context)
    p['scope']['sdk_id'] = 'reviewed-model-builds-sha256:' + digest(builds)
    ctx['scope'] = deepcopy(p['scope'])
    ctx['resources']['scope'] = deepcopy(p['scope'])
    ctx['resources']['program_digest'] = digest(p)
    c = unknown_contract(p['scope'], sorted({t['operation'] for t in p['tasks']}))
    return p, c, ctx


def bound_rules(scope, builds):
    check_builds(builds)
    if (scope.get('runtime_mode') != 'cmodel' or scope.get('programming_model') != 'rv' or
            scope.get('sdk_id') != 'reviewed-model-builds-sha256:' + digest(builds) or
            not _rv_target(scope.get('target'))):
        raise ValueError('binding scope mismatch')
    return {'version': MODEL_RULE, 'scope': deepcopy(scope), 'builds': deepcopy(builds),
            'api_observed': 'rvt_sync_i', 'coverage_requested': 'all_prior_tasks',
            'coverage_admitted': None, 'semantic_provider': None,
            'parameters': [{'tag':'3735928559', 'engine':'0'} for _ in range(2)],
            'status':'BOUND_MODEL_EXPERIMENT_TEXT', 'execution_allowed':False,
            'tag_rule':'nonzero_u32_format; model wrapper ignores rs; no board tag admission',
            'engine_rule':'observed model wrapper global branch; atomic model mode required',
            'model_conditions':['one fresh isolated process', 'atomic model enabled',
                'one single-core Copy invocation', 'ordered complete engine waits',
                'no configuration update before the intermediate wait', 'no scratch or aliases'],
            'unsupported':['hardware execution', 'host visibility from kernel wait', 'concurrency',
                           'board tag ownership/initialization/reuse', 'other builds or modes']}


def validate_bound_rules(rules, scope):
    """Format and identity validation only; never a new known() semantic path."""
    for x in rules.get('parameters', []):
        if (not re.fullmatch(r'[1-9][0-9]*', str(x.get('tag',''))) or
                int(x['tag']) > 0xffffffff or x.get('engine') != '0'):
            raise ValueError('invalid nonzero 32-bit tag or global engine')
    if rules != bound_rules(scope, rules.get('builds')):
        raise ValueError('changed model rule, scope, conditions or parameters')


@dataclass(frozen=True)
class PrivateBuildPermit:
    payload: str

    def as_dict(self): return json.loads(self.payload)


def admit_private_build(candidate, checked, *, inputs_digest, toolchain_sha256, purpose, inspection_args):
    """An offline compilation permit is NOT permission to load or execute.

    The caller supplies a freshly independent C inspection. Export rechecks all
    bindings against this permit; ordinary kernel_source and draft remain closed.
    """
    from .rv_lowering_check import check_candidate
    kind=candidate.as_dict().get('kind')
    if kind not in ('BOUND_MODEL_TEXT', 'BOUND_MODEL_LOOP_TEXT', 'BOUND_MODEL_WAIT_ELIDED_TEXT'):
        raise PermissionError('artifact kind has no private-build or execution permit')
    if kind=='BOUND_MODEL_WAIT_ELIDED_TEXT':
        from .rv_wait_elision_check import check_wait_elision
        fresh=check_wait_elision(*inspection_args)
    elif kind=='BOUND_MODEL_LOOP_TEXT':
        from .rv_loop_check import check_loop_candidate
        fresh=check_loop_candidate(*inspection_args)
    else:
        fresh=check_candidate(*inspection_args)
    if digest(fresh) != digest(checked) or digest(inspection_args[-1].as_dict() if hasattr(inspection_args[-1],'as_dict') else inspection_args[-1]) != digest(candidate.as_dict()):
        raise PermissionError('stale or forged independent inspection')
    d = candidate.as_dict()
    expected_structure={'BOUND_MODEL_WAIT_ELIDED_TEXT':'MATCHED_WAIT_ELIDED_MODEL_TEXT',
                        'BOUND_MODEL_LOOP_TEXT':'MATCHED_BOUND_MODEL_LOOP_TEXT'}.get(kind,'MATCHED_BOUND_MODEL_TEXT')
    if (purpose not in ('model_library', 'static_cross_inspection') or
            checked.get('structure') != expected_structure or checked.get('status') == 'INVALID' or
            checked.get('candidate_fingerprint') != digest(d) or
            inputs_digest != digest(checked.get('input_fingerprints')) or
            not re.fullmatch('[0-9a-f]{64}', toolchain_sha256)):
        raise PermissionError('private compilation requires fresh bound text inspection')
    return PrivateBuildPermit(json.dumps({'candidate':digest(d), 'inspection':digest(checked),
        'inputs':inputs_digest, 'toolchain':toolchain_sha256, 'purpose':purpose,
        'hardware_allowed':False, 'execution_allowed':False},sort_keys=True))


def export_private_build(candidate, checked, permit, *, inputs_digest, toolchain_sha256, purpose, inspection_args):
    expected=admit_private_build(candidate,checked,inputs_digest=inputs_digest,
                                toolchain_sha256=toolchain_sha256,purpose=purpose,inspection_args=inspection_args)
    if permit != expected: raise PermissionError('stale private build permit')
    return {'source':candidate.as_dict()['candidate_source'],
            'required_defines':['TILELANG_RV_EXPLICIT_PRIVATE_BUILD=1'],
            'execution_allowed':False, 'purpose':purpose, 'permit':permit.as_dict()}


def check_actual_regions(regions):
    """Nonempty guarded model allocations, not just IR's noalias promise."""
    for base, size in regions:
        if type(base) is not int or type(size) is not int or base <= 0 or size <= 0 or base+size > 2**64:
            raise ValueError('invalid runtime region')
    for i,(base,size) in enumerate(regions):
        for other,n in regions[:i]:
            if base < other+n and other < base+size:
                raise ValueError('actual input/output allocations overlap')
