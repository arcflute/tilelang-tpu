# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Reconstruct late configuration, leases and full prefixes from checked role IR and C."""
from copy import deepcopy
from itertools import product

from .rv_contracts import digest
from .rv_mapping_types import wire_equal
from .rv_native_facts import need
from .rv_order_check import CLOSED, SERIAL_GUARDS

VERSION = 'rv-pair-subset-v1'


def validate(cfg):
    from .rv_order_check import validate as validate_order
    validate_order(cfg)
    # This contract contains static, per-site synthetic facts only.
    need(set(cfg) <= set(('width attempts predict placement_budget staged adaptive class_limits '
                          'prefer_load descriptor_pool address_study execution_study prefix_study '
                          'order_study load_reference role_study subset_study scenario budget '
                          'credits reserved').split()), 'unexpected or stale study scope')
    req = cfg['subset_study']
    need(type(req) is dict and req.get('version') == VERSION and
         cfg['order_study']['route'] == 'serial' and cfg['order_study']['version'] == 'rv-order-v1'
         and not {'first_pair_study','layout_study','snapshot_study','scope_text'} & set(cfg)
         and cfg['role_study']['roles'] == 'inputs_and_output', 'subset scope')
    if req.get('domain') == 'actual':
        need(wire_equal(req, dict(version=VERSION, domain='actual')), 'actual has no provider')
        return
    need(set(req) == {'version','domain','serial','frontier','policies'}
         and req['domain'] == 'synthetic_test' and type(req['frontier']) is bool
         and wire_equal(req['serial'], dict.fromkeys(SERIAL_GUARDS, True))
         and type(req['policies']) is list and 1 <= len(req['policies']) <= 24, 'P0 assumptions')
    for p in req['policies']:
        need(type(p) is dict and set(p) == {'sites','credits','uses','lifetime'}
             and type(p['sites']) is list and 1 <= len(p['sites']) <= 4
             and type(p['credits']) is int and p['credits'] in (1, 2)
             and p['lifetime'] in ('none','once','per_group')
             and type(p['uses']) is int and 0 <= p['uses'] <= len(p['sites'])
             and (p['lifetime'] != 'none' or not p['uses'])
             and (p['lifetime'] != 'once' or p['uses'] <= 1), 'acquisition budget')
        for site in p['sites']:
            need(type(site) is dict and set(site) ==
                 {'edge','progress','late_write_safe','disjoint_state'}
                 and site['edge'] in ('free','read','unknown')
                 and all(v is None or type(v) is bool for k,v in site.items() if k != 'edge'),
                 'site evidence')
    # Exhaustive counterfactuals require their own explicit free and blocked premises.
    if req['frontier']:
        for edge in ('free','read'):
            need(any(p['lifetime']=='per_group' and p['credits']==2 and
                     p['uses']==len(p['sites']) and all(
                         s['edge']==edge and s['progress'] and s['late_write_safe']
                         and s['disjoint_state'] for s in p['sites'])
                     for p in req['policies']), 'missing frontier premise')


def optimum(classes, uses):
    """Enumeration oracle, including the serial baseline. Leftmost bit issues first."""
    order = []
    for bits in product('01', repeat=len(classes)):
        if bits.count('1') > uses or any(b == '1' and c in 'UX' for b,c in zip(bits, classes)):
            continue
        gain = sum(c == 'F' and b == '1' for c,b in zip(classes,bits))
        order.append((gain, -bits.count('1'), ''.join(bits)))
    return max(order)[2]


def expected(policy, count):
    need(len(policy['sites']) == count, 'wrong pair set')
    classes = ''
    for s in policy['sites']:
        values = [s[k] for k in s if k != 'edge']
        if any(v is False for v in values):
            classes += 'X'
        elif not all(values):
            classes += 'U'
        else:
            classes += {'unknown':'U', 'read':'B', 'free':'F'}[s['edge']]
    limit = 0 if policy['credits'] < 2 else policy['uses']
    mask = optimum(classes, limit)
    why = dict(F='no additional gate', B='publication before both reads',
               U='missing premise', X='conflict')
    return dict(classes=classes, reasons=[why[v] for v in classes], mask=mask,
                missed_free=classes.count('F')-mask.count('1'))


def _pairs(trial, original):
    """Read the old wait boundaries in command order, before considering any omissions."""
    groups, pending = [], []
    for e in trial['shadow']['native_descriptor']:
        if e['kind'] == 'issue':
            pending.append(int(e['source_ordinal']))
        if e['kind'] == 'wait':
            groups.append(pending)
            pending = []
    need(not pending and wire_equal(groups,original['groups']), 'source boundaries')
    return [g for g in groups if len(g)==2]


def inspect_unit(shadow, original, mask, unit, frontier):
    from .rv_order_text_check import _inspect
    from .rv_execution_check import reference
    need(set(unit) == {'header','instructions','native','runs'}, 'unrecognized unit field')
    case, ledger = _inspect(shadow, original, unit['header'], unit['instructions'],
                            unit['native'], subset=mask)
    pairs = [g for g in case['groups'] if len(g)==2]
    need(ledger['waits'] == len(original['issued'])-mask.count('1')
         and ledger['peak'] == case['credits'] == (2 if pairs else 1), 'credit or wait count')
    required = {'free': []}
    if frontier and pairs:
        required['blocked'] = pairs
    need(set(unit['runs']) == set(required), 'missing or unsolicited stage')
    for label, edges in required.items():
        record = unit['runs'][label]
        witnesses = record['witnesses']
        need(type(witnesses) is list and len(witnesses)==2*len(edges), 'both reads need evidence')
        other = reference(case, edges, 'read', witnesses)
        want = dict(other, witnesses=witnesses, edges=edges, boundary='read',
                    distinct_outputs=1, deadlock=False, exhaustive=True,
                    cut_sizes=[1]*len(case['groups']))
        need(wire_equal(record, want), 'independent read-before-publication traversal')
    # Group drain releases the descriptor contents. The reservation may last
    # beyond that drain. No second acquisition follows a single-use claim.
    held = []
    for group, drain in zip(case['groups'], ledger['leases']):
        if len(group) == 2:
            d = case['issued'][group[0]]['descriptors'][1]
            owner, generation, configure, _, issue = drain['fields'][d['register']]
            need(owner == group[0] and generation == len(held)+1 and configure < issue
                 and issue < drain['until'] and (not held or held[-1]['drain'] < configure),
                 'descriptor still in use')
            held.append(dict(load=owner, register=d['register'], generation=generation,
                             configure=configure, issue=issue, drain=drain['until'],
                             reservation_end='exit' if len(pairs)==1 else drain['until']))
    ledger['spare'] = held
    return ledger


def audit(roots, result):
    """Called after the role and serial audits, with the original request and IR."""
    from .rv_mixed_completion import decode
    real, spec, cfg, anchor, ordered, identity, images = roots
    validate(cfg)
    req = cfg['subset_study']
    if req['domain'] == 'actual':
        need(wire_equal(result, dict(CLOSED, version=VERSION, status='UNKNOWN', domain='actual',
                                    reason='unbound wait and descriptor ownership')), 'provider')
        return {}
    r = anchor['trial']
    shadow = r['shadow']
    need(anchor['control']=='NOT_REQUESTED' and r['staged']['status']=='VALID_UNDER_CONTRACT'
         and wire_equal(shadow['source_identity'], identity)
         and shadow['schedule_after_address'] == anchor['export']['allocated_ir']
         and 'G_pre' not in ordered and len(images)==3, 'role identity')
    original = decode(real, spec, shadow, cfg)
    need(wire_equal(original, r['staged']['case']), 'assigned case')
    pairs = _pairs(r, original)
    n = len(pairs)
    need(1 <= n <= 4 and len(original['issued']) ==
         sum(t['kind']=='store' for t in original['source'])*4 ==
         sum(t['kind']=='add' for t in original['source'])*4, 'unsupported graph')
    auto = [expected(p, n) for p in req['policies']]
    masks = set(map(''.join, product('01',repeat=n))) if req['frontier'] else {
        '0'*n, *(item['mask'] for item in auto)}
    units = result['units']
    need(type(units) is dict and set(units)==masks, 'missing physical subset')
    root = digest(roots)
    want = dict(CLOSED, version=VERSION, status='OBSERVED', root=root, pairs=pairs,
                automatic=auto, units=units, binding=digest([root, auto, units]))
    need(wire_equal(result, want), 'stale assignment or automatic choice')
    return {mask:inspect_unit(shadow,original,mask,unit,req['frontier'])
            for mask,unit in units.items()}


def verify_export(roots, result):
    material = dict(result)
    ledger = material.pop('checked', None)
    expected = audit(roots, material)
    need(wire_equal(ledger, expected or None), 'exported configuration or lifetime')
    return 'MATCHED'


def checked(target, mod, *roots):
    from .rv_pair_subset import produce
    try:
        frozen = digest(roots)
        _, spec, cfg, anchor, *_ = roots
        if 'trial' not in anchor:
            return dict(CLOSED, status='UNSUPPORTED', reason='no assigned role layout')
        produced = produce(mod, target, *deepcopy((spec,cfg,anchor)), frozen)
        report = deepcopy(produced)
        ledgers = audit(roots, report)
        need(digest(roots)==frozen, 'mutated subset input')
        if ledgers:
            report['checked'] = ledgers
        return report
    except Exception as exc:
        return dict(CLOSED, status='BOUNDED' if isinstance(exc,TimeoutError) else 'INVALID',
                    reason=type(exc).__name__+': '+str(exc)[:240])
