# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Check fresh N2 test units from an independently verified role assignment."""
from .rv_contracts import digest
from .rv_mapping_types import wire_equal
from .rv_native_facts import need
from .rv_order_check import CLOSED, DESCRIPTOR_VERSION, validate

VERSION = 'rv-first-pair-test-v1'
BASE = ('#if !defined(USING_CMODEL) || !defined(__tpub_7_1_e__) || '
        '!defined(__bm1690e__) || !defined(__sg2260e__) || '
        '!defined(TILELANG_TPU_RV) || !defined(kernel_EXPORTS) || defined(USING_PCIE)\n'
        '#error TILELANG_RV_FIRST_PAIR_TEST_ONLY\n#endif\n')
SERIAL = (BASE + '#if !defined(TILELANG_RV_DESCRIPTOR_TEST) || defined(TILELANG_RV_OBJECT_ONLY)\n'
          '#error TILELANG_RV_DESCRIPTOR_TEST_ONLY\n#endif\n')
OBJECT = (BASE + '#if !defined(TILELANG_RV_OBJECT_ONLY) || defined(TILELANG_RV_DESCRIPTOR_TEST)\n'
          '#error TILELANG_RV_RELOCATABLE_ONLY\n#endif\n')


def validate_request(cfg):
    validate(cfg)
    study = cfg['order_study']
    need(cfg['first_pair_study'] == VERSION and study['version'] == DESCRIPTOR_VERSION
         and study['route'] == 'compare' and cfg['role_study']['roles'] == 'inputs_and_output'
         and 'layout_study' not in cfg, 'expected a fixed no-control descriptor comparison')


def examine(roots, label, raw):
    """Derive instruction positions from the candidate text and original V2 operations."""
    from .rv_execution_check import reference
    from .rv_mixed_completion import decode, gated, serial_descriptor
    from .rv_order_text_check import _inspect

    real, spec, cfg, anchor, order, identity = roots
    validate_request(cfg)
    trial = anchor['trial']
    shadow = trial['shadow']
    need(label in ('S_desc', 'G_late', 'G_pre') and raw['header']['variant'] == label
         and order['control'] == anchor['control'] == 'NOT_REQUESTED'
         and trial['staged']['status'] == 'VALID_UNDER_CONTRACT'
         and wire_equal(shadow['source_identity'], identity)
         and anchor['export']['allocated_ir'] == shadow['schedule_after_address'],
         'wrong origin or test route')
    original = decode(real, spec, shadow, cfg)
    pairs = [g for g in original['groups'] if len(g) == 2]
    need(len(pairs) == 1 and len(original['issued']) == 8, 'one independent pair required')
    serial = label == 'S_desc'
    prepared = label == 'G_pre'
    case, ledger = _inspect(shadow, original, raw['header'], raw['instructions'], raw['native'],
                            test_guard=SERIAL if serial else OBJECT)
    compare = order['S_desc' if serial else 'G_pre']['ledger']
    need(all(wire_equal(ledger[k], compare[k]) for k in ('groups', 'flow', 'waits', 'peak')),
         'changed assignment, consumer or boundary')
    if label == 'G_late':
        need(wire_equal(case, original), 'late setup changed the physical plan')
    else:
        need(all(wire_equal(ledger[k], compare[k]) for k in ('events', 'leases')),
             'changed generation or event')
    stages = {}
    for name, edges, gate in [('free', [], 'read')] + ([] if serial else [
            ('before_reads', pairs, 'read'), ('publish_only', pairs, 'publish')]):
        run = (serial_descriptor(case, original) if serial else
               gated(case, edges, gate, prepare=prepared))
        if run['status'] == 'BOUNDED':
            raise TimeoutError(run['reason'])
        need(run['status'] == 'VALID_UNDER_CONTRACT' and run['exhaustive']
             and run['terminals'] and run['distinct_outputs'] == 1
             and run['atomic']['status'] == 'ATOMIC_FULL_DRAIN_ONLY', 'incomplete phase proof')
        other = reference(case, edges, gate, run['witnesses'], prepare=prepared)
        need(wire_equal(other, {k: run[k] for k in other}), 'independent phase mismatch')
        stages[name] = run
    return dict(ledger=ledger, stages=stages, assignment=digest(shadow['schedule_after_address']),
                purpose='SERIAL_TEST' if serial else 'ET_REL_ONLY', wait='STATIC_CALL_SHAPE_MATCH')


def audit(roots, observed):
    """Reject even jointly changed observations with a newly computed outer digest."""
    units = {}
    for label in ('S_desc', 'G_late', 'G_pre'):
        data = observed['units'][label]
        raw = {k: data[k] for k in ('header', 'instructions', 'native')}
        units[label] = dict(raw, check=examine(roots, label, raw))
    key = digest(roots)
    need(wire_equal(observed, dict(CLOSED, status='OBSERVED', version=VERSION, root=key,
                                   units=units, SAFE_TO_RUN=False, binding=digest([key, units]))),
         'stale or unauthorized test units')
