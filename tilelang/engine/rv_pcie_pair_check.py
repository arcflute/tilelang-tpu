# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Consumer of a two-source description, with no device or runtime dependency."""
from .rv_contracts import digest
from .rv_descriptor_check import spare
from .rv_mapping_types import wire_equal
from .rv_native_facts import need
from .rv_order_check import CLOSED, DESCRIPTOR_VERSION, VERSION as ORDER_VERSION, validate
from .rv_pcie_ir import read_stages

VERSION = 'rv-pcie-pair-v1'
PURPOSE = 'PCIE_RV_OFFLINE_ONLY'
LABELS = ('S_desc', 'G_late')


def guard(name):
    need(name in LABELS, 'unknown pair member')
    return ('#if !defined(TILELANG_RV_PCIE_PAIR_V1) || !defined(libkernel_EXPORTS) || '
            '!defined(TILELANG_TPU_RV) || !defined(__tpub_7_1_e__) || !defined(__bm1690e__) || '
            '!defined(__sg2260e__) || !defined(__riscv) || __riscv_xlen != 64 || '
            'defined(USING_CMODEL) || defined(kernel_EXPORTS) || defined(TILELANG_TPU_TPUKERNEL) || '
            'defined(TILELANG_RV_LATE_MODEL_TEST) || defined(TILELANG_RV_DESCRIPTOR_TEST) || '
            'defined(TILELANG_RV_OBJECT_ONLY)\n#error TILELANG_RV_PCIE_OFFLINE_ONLY\n#endif\n'
            'static const char rv_pair_purpose[] __attribute__((used, section(".tilelang.rv.pcie")))'
            ' = "rv-pcie-pair-v1:' + name + '";\n')


def validate_request(cfg):
    validate(cfg)
    study = cfg['order_study']
    request = dict(version=VERSION, purpose=PURPOSE, domain='synthetic_test',
                   late_writes_preserve_dma=True, no_async_config_writers=True,
                   numeric_state_disjoint=True)
    need(wire_equal(cfg['pcie_pair_study'], request) and study['version'] == DESCRIPTOR_VERSION
         and study['route'] == 'descriptor' and cfg['role_study']['roles'] == 'inputs_and_output'
         and not {'first_pair_study', 'subset_study', 'layout_study',
                  'direction_study', 'late_model_study'} & cfg.keys()
         and spare(cfg['descriptor_pool']) == 11, 'isolated PCIe RV pair required')


def inspect(roots, units):
    from .rv_mixed_completion import decode
    from .rv_order_text_check import _inspect
    from .rv_pair_direction_check import _source_pair

    real, spec, cfg, anchor, order, identity, images = roots
    validate_request(cfg)
    trial = anchor['trial']
    shadow = trial['shadow']
    image = shadow['schedule_after_address']
    need(set(units) == set(LABELS) and anchor['control'] == order['control'] == 'NOT_REQUESTED'
         and order['contrast']['late'] == 'ONE_WAIT_BOUNDARY'
         and trial['staged']['status'] == 'VALID_UNDER_CONTRACT'
         and wire_equal(shadow['source_identity'], identity)
         and image == anchor['export']['allocated_ir']
         and digest(image) == shadow['allocated_facts']['IR_digest'], 'stale role assignment')
    operations = read_stages(images, real['allocation_use_index']['stages'], image)
    original = decode(real, spec, shadow, cfg)
    pair = _source_pair(shadow, original)
    need(wire_equal(original, trial['staged']['case']), 'changed candidate')
    serial = order['S_desc']['ledger']
    ledgers = {}
    for name in LABELS:
        unit = units[name]
        header = dict(unit['header'])
        need(set(unit) == {'header', 'instructions', 'native'} and header['variant'] == name
             and header['version'] == VERSION and header.pop('purpose') == PURPOSE,
             'source purpose')
        header['version'] = DESCRIPTOR_VERSION if name == 'S_desc' else ORDER_VERSION
        case, ledger = _inspect(shadow, original, header, unit['instructions'],
                                unit['native'], test_guard=guard(name))
        if name == 'S_desc':
            for key in ('events', 'flow', 'leases', 'groups', 'waits'):
                need(wire_equal(ledger[key], serial[key]), 'descriptor control')
        else:
            flow = dict(serial['flow'], interleavings=[[*pair, dict(orders=20, first_error=None)]])
            need(wire_equal(ledger['flow'], flow) and wire_equal(original, case), 'merged data flow')
        ledgers[name] = ledger
    waits = {k: [e[2] for e in v['events'] if e[0] == 'wait'] for k, v in ledgers.items()}
    need(waits['G_late'] == [p for p in waits['S_desc'] if p[-1] != pair[0]]
         and all(v['wrapper'] == 1 for v in ledgers.values()), 'wrong drain')
    return dict(stages=list(map(digest, images)), assignment=digest(image),
                program=digest(spec['program']), operations=operations, pair=pair,
                prefixes=waits, ledgers=ledgers)


def audit(roots, result):
    key = digest(roots)
    units = result['units']
    check = inspect(roots, units)
    need(wire_equal(result, dict(CLOSED, version=VERSION, SAFE_TO_RUN=False, root=key,
                                 status='OBSERVED', units=units, check=check,
                                 binding=digest([key, units, check]))), 'changed PCIe receipt')
