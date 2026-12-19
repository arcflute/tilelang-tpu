# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Validate the narrow load-first, shared-drain test unit from the input roots."""
from .rv_contracts import digest
from .rv_descriptor_check import spare
from .rv_first_pair_check import BASE
from .rv_mapping_types import wire_equal
from .rv_native_facts import need
from .rv_order_check import CLOSED, DESCRIPTOR_VERSION, VERSION as ORDER_VERSION, validate

VERSION = 'rv-late-model-test-v1'
GUARD = (BASE + '#if !defined(TILELANG_RV_LATE_MODEL_TEST) || defined(TILELANG_RV_OBJECT_ONLY) || '
         'defined(TILELANG_RV_DESCRIPTOR_TEST)\n#error TILELANG_RV_LATE_MODEL_TEST_ONLY\n#endif\n'
         'static const char rv_test_purpose[] __attribute__((used, section(".tilelang.rv.test")))'
         ' = "rv-late-model-test-v1";\n')


def validate_request(cfg):
    validate(cfg)
    study = cfg['order_study']
    expected = dict(version=VERSION, purpose='MODEL_TEST_SOURCE', target='cmodel',
                    domain='synthetic_test', late_writes_preserve_dma=True,
                    no_async_config_writers=True, numeric_state_disjoint=True)
    need(study['version'] == DESCRIPTOR_VERSION and study['route'] == 'descriptor'
         and cfg['role_study']['roles'] == 'inputs_and_output'
         and not {'first_pair_study', 'subset_study', 'layout_study', 'direction_study'} & cfg.keys()
         and spare(cfg['descriptor_pool']) == 11 and wire_equal(cfg['late_model_study'], expected),
         'expected one isolated late model request with a serial descriptor control')


def inspect(roots, unit):
    from .rv_mixed_completion import decode, gated
    from .rv_order_text_check import _inspect
    from .rv_pair_direction_check import _source_pair

    real, spec, cfg, anchor, order, identity = roots
    validate_request(cfg)
    trial = anchor['trial']
    shadow = trial['shadow']
    need(order['control'] == anchor['control'] == 'NOT_REQUESTED'
         and trial['staged']['status'] == 'VALID_UNDER_CONTRACT'
         and wire_equal(shadow['source_identity'], identity)
         and anchor['export']['allocated_ir'] == shadow['schedule_after_address'],
         'wrong origin or assignment')
    original = decode(real, spec, shadow, cfg)
    pair = _source_pair(shadow, original)
    need(wire_equal(original, trial['staged']['case']) and set(unit) == {'header', 'instructions', 'native'}
         and unit['header']['version'] == VERSION and unit['header']['variant'] == 'G_late',
         'wrong purpose or pair')
    # Only the request envelope is new. Use the existing segment grammar
    # on the original, unedited bytes including the full build guard.
    case, ledger = _inspect(shadow, original, dict(unit['header'], version=ORDER_VERSION),
                            unit['instructions'], unit['native'], test_guard=GUARD)
    serial = order['S_desc']['ledger']
    waits = [e[2] for e in ledger['events'] if e[0] == 'wait']
    prior = [e[2] for e in serial['events'] if e[0] == 'wait']
    # A serial control has no within-group linearizations. Require the
    # complete additional read/write check, preserving every other value.
    flow = dict(serial['flow'], interleavings=[[*pair, dict(orders=20, first_error=None)]])
    need(serial['flow']['interleavings'] == [] and wire_equal(case, original)
         and wire_equal(ledger['flow'], flow)
         and waits == [p for p in prior if p[-1] != pair[0]]
         and ledger['wrapper'] == serial['wrapper'] == 1 and ledger['peak'] == 2,
         'expected exactly one merged drain')
    stages = {}
    for key, edges, gate in [('free', [], 'read'), ('before_reads', [pair], 'read'),
                             ('publish_only', [pair], 'publish')]:
        run = gated(case, edges, gate)
        if run['status'] == 'BOUNDED':
            raise TimeoutError(run['reason'])
        need(run['status'] == 'VALID_UNDER_CONTRACT' and run['exhaustive'] and not run['deadlock']
             and run['terminals'] and run['distinct_outputs'] == 1
             and run['atomic']['status'] == 'ATOMIC_FULL_DRAIN_ONLY', 'incomplete staged check')
        stages[key] = run
    return dict(ledger=ledger, stages=stages, assignment=digest(shadow['schedule_after_address']),
                purpose='MODEL_TEST_SOURCE', wait='STATIC_CALL_SHAPE_MATCH')


def audit(roots, result):
    """Validate even if both the native observation and its receipt were re-signed."""
    from .rv_execution_check import reference

    key = digest(roots)
    raw = result['unit']
    check = inspect(roots, raw)
    case = roots[3]['trial']['staged']['case']
    pairs = [g for g in case['groups'] if len(g) == 2]
    for name, stage in check['stages'].items():
        expected = reference(case, [] if name == 'free' else pairs,
                             'publish' if name == 'publish_only' else 'read', stage['witnesses'])
        need(wire_equal(expected, {k: stage[k] for k in expected}), 'independent phase mismatch')
    need(wire_equal(result, dict(CLOSED, version=VERSION, root=key, status='OBSERVED',
                                 SAFE_TO_RUN=False, unit=raw, check=check,
                                 binding=digest([key, raw, check]))), 'changed late model receipt')
