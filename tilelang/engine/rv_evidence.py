# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Scoped evidence records, not evidence labels that confer hardware rights.

No filesystem/runtime access. The caller supplies observations; their presence
or a matching hash is not a semantic review. Real guarantee admission is pinned
in reviewed providers, never supplied by a candidate. Board guarantees remain closed.
"""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import re
from .rv_contracts import digest, fact, check_contract

PROVIDER_VERSION = 'rv-evidence-admission-v1'
# Future entries require a code-reviewed exact record digest, scope, operations,
# field, value and review basis. There is no runtime registration escape hatch.
_REVIEWED_REAL_RECORDS = ()
KINDS = ('CODE_OBSERVATION', 'WRAPPER_OBSERVATION', 'LIMITED_EXPERIMENT',
         'REVIEWED_GUARANTEE', 'REVIEWED_MODEL_GUARANTEE', 'SYNTHETIC_ASSUMPTION', 'COMPILER_POLICY')
WAIT_RIGHTS = ('execution_complete', 'source_reusable', 'target_reusable',
               'device_visible', 'host_visible', 'configuration_reusable')


def raw_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class EvidenceBundle:
    payload: str

    def as_dict(self):
        return json.loads(self.payload)


def value_fields(contract, context):
    """Basic vocabulary only; values are NOT admitted by this enumeration."""
    fields = {'facts.' + k: v for k, v in contract['facts'].items()}
    for domain in ('instruction_classes', 'operation_effects'):
        fields.update({domain + '.' + k: v for k, v in contract[domain].items()})
    for name, wait in contract['waits'].items():
        prefix = 'waits.' + name + '.'
        fields[prefix + 'coverage'] = fact(wait['coverage'], 'SYNTHETIC' if contract['kind']=='synthetic' else 'UNKNOWN', ['explicit contract shape, not an observed SDK capability'])
        for key in WAIT_RIGHTS:
            if key in ('device_visible', 'host_visible'):
                original = wait['facts'].get('target_visible_to', fact())
                values = original.get('value')
                f = deepcopy(original)
                f['value'] = key.split('_')[0] in values if isinstance(values, list) else None
                fields[prefix + key] = f
            else:
                fields[prefix + key] = wait['facts'].get(key, fact())
    for key in ('capacity_per_lane', 'budget_per_lane', 'reserved_per_lane', 'outstanding_commands'):
        fields['resources.' + key] = context.get('resources', {}).get(key, fact())
    return fields


def collect_evidence(program, contract, context, *, code=None, records=()):
    """Create immutable records; explicitly synthetic assumptions stay synthetic.

    External historical records are recorded without reading their paths or
    upgrading their meaning. Private paths/excerpts need not enter public code.
    """
    rows = []
    operations = sorted({t['operation'] for t in program['tasks']})
    for field, f in value_fields(contract, context).items():
        resource = field.startswith('resources.')
        source = context if resource else contract
        synthetic = contract['kind'] == 'synthetic' and context.get('domain') == 'synthetic_test' and f.get('status') == 'SYNTHETIC'
        policy = field == 'resources.budget_per_lane' and not synthetic
        from .rv_model_contracts import valid_provider
        model = (not resource and valid_provider(contract,context) and contract['provider']['program_digest']==digest(program)
                 and f.get('status')=='EVIDENCE_SUPPORTED' and field!='waits.all.host_visible')
        rows.append({'id': field, 'field': field, 'value': deepcopy(f.get('value')),
                     'claim': field + ' has the separately stated value', 'operations': operations,
                     'scope': deepcopy(program['scope']),
                     'kind': 'SYNTHETIC_ASSUMPTION' if synthetic else 'REVIEWED_MODEL_GUARANTEE' if model else 'COMPILER_POLICY' if policy else 'CODE_OBSERVATION',
                     'source': {'uri': 'context' if resource else 'contract', 'sha256': digest(source),
                                'locator': field, 'summary': 'explicit finite assumption' if synthetic else 'unadmitted input observation'},
                     'supported_scope': 'this exact finite program and identity only',
                     'unsupported_scope': ['hardware execution authorization', 'other SDKs/modes', 'physical overlap']})
    if code is not None:
        rows.append({'id': 'actual_C', 'field': 'observations.C', 'value': raw_sha(code['source']),
                     'claim': 'actual generated C artifact is available for structural checking',
                     'operations': operations, 'scope': deepcopy(program['scope']), 'kind': 'CODE_OBSERVATION',
                     'source': {'uri': 'generated:C', 'sha256': raw_sha(code['source']), 'locator': 'whole artifact',
                                'summary': 'identity only; arguments/order must be independently inspected'},
                     'supported_scope': 'C structure only', 'unsupported_scope': ['completion', 'reuse', 'visibility']})
    rows.extend(deepcopy(list(records)))
    data = {'schema': 1, 'provider_version': PROVIDER_VERSION, 'program_digest': digest(program),
            'contract_digest': digest(contract), 'context_digest': digest(context), 'records': rows}
    return EvidenceBundle(json.dumps(data, sort_keys=True, allow_nan=False))


def admit_evidence(program, contract, context, bundle, code=None):
    """Admit each field against identity + reviewed provider, never a label."""
    data = bundle.as_dict() if isinstance(bundle, EvidenceBundle) else deepcopy(bundle)
    invalid, gaps = check_contract(contract, context)
    rows, grants, ids = [], {}, set()
    fields = value_fields(contract, context)
    if (data.get('schema') != 1 or data.get('provider_version') != PROVIDER_VERSION or
            data.get('program_digest') != digest(program) or data.get('contract_digest') != digest(contract) or
            data.get('context_digest') != digest(context)):
        invalid.append('evidence_identity_changed')
    if not isinstance(data.get('records'), list) or len(data['records']) > 256:
        return {'grants': {}, 'records': [], 'violations': invalid + ['evidence_budget_or_schema'], 'obligations': gaps}
    want_ops = sorted({t['operation'] for t in program['tasks']})
    synthetic = (contract['kind'] == 'synthetic' and context.get('domain') == 'synthetic_test' and
                 str(program['scope'].get('target')).startswith('synthetic:') and program['scope'].get('runtime_mode') == 'synthetic')
    for record in data['records']:
        status, reason = 'RECORDED_NOT_A_GUARANTEE', 'source identity or limited observation does not establish semantics'
        if not isinstance(record, dict):
            invalid.append('evidence_record_schema'); continue
        rid, field = record.get('id'), record.get('field')
        source = record.get('source', {})
        if (not isinstance(rid, str) or rid in ids or not isinstance(field, str) or record.get('kind') not in KINDS or
                not isinstance(source, dict) or not isinstance(source.get('sha256'), str) or
                not re.fullmatch('[0-9a-f]{64}', source['sha256']) or
                not all(isinstance(source.get(k), str) and source[k] for k in ('uri','locator','summary')) or
                not isinstance(record.get('claim'), str) or not record.get('supported_scope') or
                not isinstance(record.get('unsupported_scope'), list)):
            invalid.append('evidence_record_schema'); continue
        ids.add(rid)
        if record.get('scope') != program['scope'] or sorted(record.get('operations', [])) != want_ops:
            invalid.append('evidence_scope_or_operation_mismatch'); status = 'REJECTED_SCOPE'
        elif record['kind'] == 'SYNTHETIC_ASSUMPTION':
            backing = context if field.startswith('resources.') else contract
            expected = fields.get(field, {})
            if (not synthetic or expected.get('status') != 'SYNTHETIC' or not expected.get('evidence') or
                    source['sha256'] != digest(backing) or digest(record.get('value')) != digest(expected.get('value'))):
                invalid.append('synthetic_evidence_misapplied'); status = 'REJECTED_SYNTHETIC'
            else:
                grants[field] = deepcopy(record['value']); status = 'ADMITTED_SYNTHETIC_ONLY'
                reason = 'exact finite synthetic input; not a real guarantee'
        elif record['kind'] == 'REVIEWED_MODEL_GUARANTEE':
            from .rv_model_contracts import valid_provider
            if (valid_provider(contract,context) and contract['provider']['program_digest']==digest(program)
                    and not field.startswith('resources.')
                    and field in fields and fields[field]['status']=='EVIDENCE_SUPPORTED'
                    and field!='waits.all.host_visible' and source['sha256']==digest(contract)
                    and digest(record.get('value'))==digest(fields[field]['value'])):
                grants[field]=deepcopy(record['value']);status='ADMITTED_MODEL_ONLY'
                reason='exact partial Copy model implementation provider; no hardware or host permission'
            else:
                invalid.append('model_evidence_scope_or_claim_mismatch');status='REJECTED_MODEL'
        elif record['kind'] == 'REVIEWED_GUARANTEE':
            # No current record qualifies. A future provider change must pin the
            # whole claim, its reviewed field/value and exact applicability.
            if not synthetic and digest(record) in _REVIEWED_REAL_RECORDS:
                grants[field] = deepcopy(record.get('value')); status = 'ADMITTED_REVIEWED_REAL'
            else:
                gaps.append('no_reviewed_provider:' + field); status = 'NOT_ADMITTED'
        elif record['kind'] == 'COMPILER_POLICY':
            cap = context.get('resources', {}).get('capacity_per_lane', {}).get('value')
            value = record.get('value')
            if (field == 'resources.budget_per_lane' and type(value) is int and value > 0 and
                    type(cap) is int and value <= cap and source['sha256'] == digest(context) and
                    value == fields[field].get('value')):
                grants[field] = value; status = 'ADMITTED_COMPILER_POLICY_ONLY'
                reason = 'allocation policy ceiling; does not admit physical capacity/reserved regions/credits'
        elif source['uri'] == 'generated:C':
            if code is None or raw_sha(code['source']) != source['sha256']:
                invalid.append('evidence_C_source_changed'); status = 'REJECTED_SOURCE'
            else: status = 'IDENTITY_MATCHED_STRUCTURE_ONLY'
        rows.append({'id': rid, 'field': field, 'kind': record['kind'], 'status': status, 'reason': reason})
    for field in fields:
        if grants.get(field) is None:
            gaps.append('guarantee_unknown:' + field)
    if invalid:
        # In particular, no partly valid synthetic bundle can lend rights to a
        # mismatched real scope or survive a stale evidence/context identity.
        grants = {}
    return {'provider': PROVIDER_VERSION, 'reviewed_real_registry_digest': digest(_REVIEWED_REAL_RECORDS),
            'grants': grants, 'records': rows, 'violations': sorted(set(invalid)), 'obligations': sorted(set(gaps)),
            'execution_authorization': False}


def restrict_budget(context, budget_per_lane):
    """A compiler policy may shrink its budget; it cannot edit hardware facts."""
    result = deepcopy(context)
    old = result['resources']['budget_per_lane'].get('value')
    if type(old) is not int or type(budget_per_lane) is not int or not 0 < budget_per_lane <= old:
        raise ValueError('policy may only reduce an established task budget')
    result['resources']['budget_per_lane']['value'] = budget_per_lane
    return result
