# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Read the two complete native observations, including guards and the wrapper."""
from .rv_contracts import digest
from .rv_order_check import CLOSED, ET_REL_VERSION, MODEL_UNIT_VERSION, validate
from .rv_mapping_types import wire_equal
from .rv_native_facts import need
from .rv_order_layout_check import _packets, MIXED_GUARD


MODEL = ('#if !defined(USING_CMODEL) || !defined(__tpub_7_1_e__) || !defined(__bm1690e__) || '
         '!defined(__sg2260e__) || !defined(TILELANG_TPU_RV) || !defined(kernel_EXPORTS) || '
         'defined(USING_PCIE)\n#error TILELANG_RV_STATIC_MODEL_ONLY\n#endif\n')
MODEL_TEST = ('#if !defined(USING_CMODEL) || !defined(__tpub_7_1_e__) || !defined(__bm1690e__) || '
              '!defined(__sg2260e__) || !defined(TILELANG_TPU_RV) || !defined(kernel_EXPORTS) || '
              'defined(USING_PCIE)\n#error TILELANG_RV_SERIAL_MODEL_TEST_ONLY\n#endif\n')
SYNC = '  rvt_sync_i(0xdeadbeef, 0);\n'


def inspect(entry, actual, table, fn, version=ET_REL_VERSION):
    """Only compare. Do not construct a compiler input from a protected source."""
    need(version in (ET_REL_VERSION, MODEL_UNIT_VERSION), 'serial source purpose')
    guard = MODEL if version == ET_REL_VERSION else MODEL_TEST
    ref = entry['native']
    head, packets, tail = _packets(ref['source'], ref['events'], fn)
    text = actual['source']
    need(set(actual) == {'source', 'events'} and text.isascii() and text.startswith(guard),
         'static object scope')
    need(head.startswith(MIXED_GUARD) and
         text.startswith(head[len(MIXED_GUARD):], len(guard)), 'prologue mismatch')
    pos = len(guard) + len(head) - len(MIXED_GUARD)
    base = text.index('void '+fn+'(')
    rows = entry['instructions']
    need(len(rows) == len(packets) == 8 and len(table) == 3*len(rows), 'two full tiles')
    original = [row['source'] for row in rows] == list(map(str, range(len(rows))))
    header = entry['header']
    need(header['variant'] == ('S_layout' if original else 'S_order')
         and header['version'] == ('rv-serial-layout-v1' if original else 'rv-order-v1'),
         'incorrect serial variant')
    prefix, proof, segments = [], [], []
    for rank, row in enumerate(rows):
        source = row['source']
        prefix.append(source)
        marker = 3*rank+2
        views, setup, issue, wait = packets[rank]
        config, send, end = table[marker-2:marker+1]
        origin = '|'.join([source, send['task'], send['origin'], send['iteration'], header['pool']])
        need(set(send) == {'kind','source_ordinal','span','task','origin','iteration',
                           'node_index','pool','load_tr'} and row['span'].split(':', 2)[-1] == origin
             and send['pool'] == header['pool'], 'serial source identity')
        need(wire_equal(config, dict(send, kind='configure')) and send['kind'] == 'issue'
             and send['source_ordinal'] == source and send['span'] == row['span']
             and send['node_index'] == row['rank'] == str(rank)
             and send['load_tr'] == row['tr'] == ('9' if 'rvt_dma_ld(' in issue else '0')
             and row['step'] == 'single', 'wrong issue or register')
        need(wire_equal(end, dict(kind='wait', event_id=str(marker), node_index=str(rank+1),
                                  coverage='all_prior_tasks', covers=','.join(sorted(prefix))))
             and wait == '  __tilelang_shadow_wait('+str(marker)+', 0xdeadbeef, 0);\n'
             and row['wait'] == str(marker) and row['prefix'] == ','.join(prefix),
             'incomplete or misplaced wait')
        for part, piece in zip(('views','configure','issue','wait'), (views,setup,issue,SYNC)):
            need(text.startswith(piece, pos), 'static serial '+part+' at rank '+str(rank))
            segments.append((str(pos-base), str(pos-base+len(piece))))
            pos += len(piece)
        proof.append(dict(source=source, rank=rank, prefix=list(prefix), issue=issue.strip(),
                          offset=pos-len(SYNC), tag=0xdeadbeef, engine=0))
    need(len(set(prefix)) == len(rows) and text[pos:] == tail and tail.count('rvt_sync_i(') == 1,
         'wrapper or exit mismatch')
    need(len(actual['events']) == len(ref['events']), 'native observation count')
    for old, observed in zip(ref['events'], actual['events']):
        if old['kind'] == 'order_segment':
            lo, hi = segments.pop(0)
            old = dict(old, begin=lo, end=hi)
        need(wire_equal(old, observed), 'native observation mismatch '+old['kind'])
    need(not segments, 'native segmentation')
    return dict(status='STATIC_CALL_SHAPE_MATCH', tasks=proof, wrapper=1, text=digest(text))


def audit_pair(roots, result):
    """Rejoin the export to the original verified allocation, not a producer's receipt."""
    _audit(roots, result, ET_REL_VERSION)


def audit_model_pair(roots, result):
    """Check the new test sources against the caller's validated serial schedules."""
    _audit(roots, result, MODEL_UNIT_VERSION)


def _audit(roots, result, version):
    spec, cfg, anchor, ordered, layout, identity = roots
    validate(cfg)
    shadow = anchor['trial']['shadow']
    data = layout['result']['material']
    need(wire_equal(identity, shadow['source_identity']) and len(spec['program']['tasks']) == 8
         and ordered['control'] == 'NOT_REQUESTED' and layout['status'] == 'OBSERVED'
         and cfg['order_study']['version'] == version, 'static input scope')
    pair = {}
    for label, entry, image in (('S_layout', data, data['after']),
                                ('S_order', ordered['S_order'], shadow['schedule_after_address'])):
        raw = result['pair'][label]
        table = raw['events']
        for rank, row in enumerate(entry['instructions']):
            original = data['events'][3*int(row['source'])]
            need(wire_equal(table[3*rank], dict(original, node_index=str(rank))),
                 'changed original call')
        checks = inspect(entry, raw['native'], table, shadow['reference_facts']['function'], version)
        pair[label] = dict(check=checks, native=raw['native'], events=table, assignment=digest(image))
    key = digest(roots)
    need(wire_equal(result, dict(CLOSED, version=version, SAFE_TO_RUN=False,
                                 status='OBSERVED', root=key, pair=pair, binding=digest([key, pair]))),
         'changed static export')
