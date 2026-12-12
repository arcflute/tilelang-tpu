# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent resource context, never inferred from candidate allocations.

Capacity is an address-space/model ceiling; budget is simultaneous live native
reservation bytes per lane. Neither is an empirical SG2260E hardware claim.
"""
from copy import deepcopy
from .rv_contracts import digest, fact
from .taskgraph import native_metadata


def original_capacity(program):
    explicit, banks = set(), set()
    for obj in program['objects'].values():
        if obj['space'] != 'LMEM' or not isinstance(obj.get('native'), dict):
            continue
        n = obj['native']
        if type(n.get('capacity_per_lane')) is int and n['capacity_per_lane'] > 0:
            explicit.add(n['capacity_per_lane'])
        if all(type(n.get(k)) is int and n[k] > 0 for k in ('bank_bytes', 'bank_count')):
            banks.add(n['bank_bytes'] * n['bank_count'])
    inconsistent = len(explicit) > 1 or len(banks) > 1
    values = explicit | banks
    return min(values) if values and not inconsistent else None, inconsistent


def resource_context(program, *, budget=None, capacity=None, reserved=None, synthetic=False, outstanding=None):
    """Build a NEW trusted input from the original program plus explicit policy.

    Callers must retain this input independently from a candidate. In real mode
    default budget/reserved areas are unknown. Synthetic numbers are assumptions.
    A supplied capacity cannot relax a known original ceiling.
    """
    ceiling, _ = original_capacity(program)
    if capacity is None:
        capacity = ceiling
    status = 'SYNTHETIC' if synthetic else 'LIMITED_OBSERVATION'
    def f(v, basis):
        return fact(v, status if v is not None else 'UNKNOWN', [basis] if v is not None else [])
    return {'schema': 1, 'scope': deepcopy(program['scope']), 'program_digest': digest(program),
            'capacity_per_lane': f(capacity, 'synthetic capacity assumption' if synthetic else 'original compiler allocation model; not physical-board capacity'),
            'budget_per_lane': f(budget, 'explicit task allocation budget'),
            'reserved_per_lane': f(reserved, 'explicit reserved address intervals'),
            'outstanding_commands': f(outstanding, 'explicit bound on issued commands without established execution completion; NOT engines'),
            'outstanding_definition': 'issued_without_execution_completion',
            'max_versions_per_object': 2, 'max_addresses_per_input_family': 2,
            'interpretation': 'same per-lane coordinate system; budget counts live reservation union, not historical allocation sum'}


def bounds(program, context):
    """Validate independent bounds and original cross-object consistency."""
    errors, gaps = [], []
    r = context.get('resources')
    ceiling, inconsistent = original_capacity(program)
    if inconsistent:
        errors.append('inconsistent_original_capacity')
    if not isinstance(r, dict):
        return {'capacity': ceiling, 'budget': None, 'reserved': None, 'outstanding': None, 'versions': 2}, errors, ['resource_context_missing']
    if r.get('schema') != 1 or r.get('scope') != program['scope'] or r.get('program_digest') != digest(program):
        errors.append('resource_context_identity_mismatch')
    result = {}
    for field, key in [('capacity_per_lane','capacity'), ('budget_per_lane','budget'), ('reserved_per_lane','reserved'), ('outstanding_commands','outstanding')]:
        f = r.get(field)
        if field == 'outstanding_commands' and field not in r:
            gaps.append('resource_unknown:' + field); result[key] = None; continue
        if not isinstance(f, dict) or f.get('status') not in ('SYNTHETIC','LIMITED_OBSERVATION','EVIDENCE_SUPPORTED','UNKNOWN'):
            errors.append('invalid_resource_fact:' + field); result[key] = None; continue
        if f['status'] == 'SYNTHETIC' and context.get('domain') != 'synthetic_test':
            errors.append('synthetic_resource_on_real_target')
        v = f.get('value')
        if f['status'] == 'UNKNOWN' or not f.get('evidence') or v is None:
            gaps.append('resource_unknown:' + field); result[key] = None; continue
        if key in ('capacity','budget','outstanding'):
            if type(v) is not int or v <= 0:
                errors.append('invalid_resource_value:' + field); v = None
        elif not isinstance(v, list) or any(not isinstance(x, (list,tuple)) or len(x)!=2 or
                any(type(y) is not int for y in x) or not 0 <= x[0] < x[1] for x in v):
            errors.append('invalid_reserved_intervals'); v = None
        result[key] = v
    if 'outstanding_definition' not in r:
        gaps.append('outstanding_definition_unknown')
        result['outstanding'] = None
    elif r['outstanding_definition'] != 'issued_without_execution_completion':
        errors.append('unsupported_outstanding_definition')
    if ceiling is not None:
        if result['capacity'] is not None and result['capacity'] > ceiling:
            errors.append('resource_ceiling_relaxes_original')
        result['capacity'] = ceiling if result['capacity'] is None else min(ceiling,result['capacity'])
    if result['capacity'] is not None and result['budget'] is not None and result['budget'] > result['capacity']:
        errors.append('budget_exceeds_capacity')
    if r.get('max_versions_per_object') != 2 or r.get('max_addresses_per_input_family') != 2:
        errors.append('unsupported_version_limit')
    if 'class_outstanding' in r:
        limits = r['class_outstanding']
        if (context.get('domain') != 'synthetic_test' or not isinstance(limits,dict)
                or set(limits) != {'tensor_dma','tensor_arithmetic'}
                or result['outstanding'] != 2
                or any(type(v) is not int or v != 1 for v in limits.values())):
            errors.append('invalid_synthetic_class_limits')
        else:
            result['class_outstanding'] = dict(limits)
    result['versions'] = 2
    return result, errors, gaps


def union_bytes(intervals):
    """Per-lane intervals only; callers must establish compatible geometry."""
    total, end = 0, None
    for lo, hi in sorted(intervals):
        total += hi - max(lo, end if end is not None else lo) if end is None or hi > end else 0
        end = hi if end is None else max(end, hi)
    return total
