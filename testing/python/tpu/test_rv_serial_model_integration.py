# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Collect two new model test translation units. No SDK, linker or launch here."""
from contextlib import ExitStack
from unittest.mock import patch

from test_rv_order_integration import (WORK, request, observe, make, save, compile_one,
                                       rv_snapshot_scope, rv_scope_text)
from tilelang.engine import rv_serial_objects, rv_order_check, rv_order_layout_check
import tvm


def run():
    cfg = request(32832, 'serial')
    cfg['layout_study'] = rv_order_layout_check.VERSION
    cfg['order_study'].update(version=rv_order_check.MODEL_UNIT_VERSION,
                              target='cmodel', format='TEST_SOURCE')
    program = make(2)
    ordinary = compile_one('off', program).kernel_source
    assert compile_one('explain', program, rv_taskgraph='explain').kernel_source == ordinary
    emit = rv_serial_objects._emit_model

    def wrong_wait(*args):
        result = emit(*args)
        pos = result['source'].index('rvt_sync_i(')
        stop = result['source'].index('\n', pos)
        result['source'] = result['source'][:pos] + result['source'][stop:]
        return result

    with patch.object(rv_serial_objects, '_emit_model', wrong_wait):
        bad, _ = observe('bad', program, cfg, ordinary)
    failure = bad['model_test_units']
    assert failure['status'] == 'INVALID' and 'pair' not in failure
    assert bad['serial_layout']['status'] == 'OBSERVED'
    m, _ = observe('pair', program, cfg, ordinary)
    assert 'static_objects' not in m
    pair = m['model_test_units']
    assert pair['status'] == 'OBSERVED' and not pair['SAFE_TO_RUN'], pair.get('reason')
    assert pair['execution_allowed'] is False and pair['SDK_wait_binding'] == 'UNBOUND'
    d = m['serial_layout']['result']
    a = m['role_comparison']['trial']['shadow']
    assert d['evidence']['addresses'] == a['actual_addresses']
    for case in ('bad', 'pair'):
        role = m if case == 'pair' else bad
        shadow = role['role_comparison']['trial']['shadow']
        for field, name in (('schedule_source', 'role.c'), ('schedule_before_text', 'role_before.tir'),
                            ('schedule_after_text', 'role_after.tir')):
            (WORK/case/name).write_bytes(shadow[field].encode())
    for label, ref in [('S_order', m['ordered']['S_order']), ('S_layout', d['material'])]:
        item = pair['pair'][label]
        assert len(item['check']['tasks']) == 8 and item['check']['wrapper'] == 1
        (WORK/'pair'/(label+'.c')).write_bytes(ref['native']['source'].encode())
        (WORK/'pair'/(label+'.test.c')).write_bytes(item['native']['source'].encode())
    for key in ('before', 'after'):
        (WORK/'pair'/('layout_'+key+'.tir')).write_text(tvm.ir.load_json(d['material'][key]).script())
    assert compile_one('off', program).kernel_source == ordinary
    save(WORK/'reentry.json', dict(rejection=failure, recovered=pair['binding'],
                                   ordinary_unchanged=True))


if __name__ == '__main__':
    with ExitStack() as stack:
        traps = [stack.enter_context(patch.object(obj, name, side_effect=AssertionError(name)))
                 for obj, name in ((rv_serial_objects, '_emit'), (rv_snapshot_scope, 'plan'),
                                   (rv_scope_text, 'describe'))]
        run()
        assert not any(t.call_count for t in traps)
