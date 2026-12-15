# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Compiler-only static pair, including direct native rejection and re-entry."""
from contextlib import ExitStack
from copy import deepcopy
from unittest.mock import patch
import os

from test_rv_order_integration import (WORK, request, observe, make, save, compile_one,
                                       rv_snapshot_scope, rv_scope_text)
from tilelang.engine import rv_serial_objects, rv_order_check, rv_order_layout_check
import tvm


def run():
    cfg = request(32832, 'serial')
    cfg.update(layout_study=rv_order_layout_check.VERSION)
    cfg['order_study'].update(version=rv_order_check.ET_REL_VERSION, target='cmodel', format='ET_REL')
    f = make(2)
    c = compile_one('off', f).kernel_source
    assert compile_one('explain', f, rv_taskgraph='explain').kernel_source == c
    real = rv_serial_objects._emit
    rejected = {}

    def inject(target, mod, image, events, calls, entry):
        for name in ('image', 'tr', 'covers', 'variant', 'prefix', 'omit', 'duplicate'):
            plan, tbl = deepcopy(entry), deepcopy(events)
            if name == 'covers':
                tbl[2]['covers'] = '7'
            elif name == 'variant':
                plan['header']['variant'] = 'G_pre'
            elif name == 'omit':
                tbl.pop()
            elif name == 'duplicate':
                tbl.append(tbl[-1])
            elif name != 'image':
                plan['instructions'][0][name] = '11'
            try:
                real(target, mod, image+' ' if name == 'image' else image, tbl, calls, plan)
            except Exception as exc:
                assert 'invalid RV' in str(exc), exc
                rejected[name] = str(exc).split('invalid RV')[-1][:120]
            else:
                raise AssertionError(name)
            save(WORK/'native_faults.json', rejected)
        observed = real(target, mod, image, events, calls, entry)
        observed['source'] = observed['source'].replace('0xdeadbeef, 0', '0xdeadbeef, 1', 1)
        return observed

    if os.environ['RV_STUDY_SET'] == 'fault':
        with patch.object(rv_serial_objects, '_emit', inject):
            m, _ = observe('bad', f, cfg, c)
        result = m['static_objects']
        assert result['status'] == 'INVALID' and 'pair' not in result and len(rejected) == 7
        assert m['serial_layout']['status'] == 'OBSERVED'
    m, _ = observe('pair', f, cfg, c)
    out = m['static_objects']
    assert out['status'] == 'OBSERVED' and not out['SAFE_TO_RUN'], out.get('reason')
    folder = WORK/'pair'
    data = m['serial_layout']['result']['material']
    for name, entry in [('S_order', m['ordered']['S_order']), ('S_layout', data)]:
        native = out['pair'][name]
        assert len(native['check']['tasks']) == 8 and native['check']['wrapper'] == 1
        (folder/(name+'.c')).write_bytes(entry['native']['source'].encode())
        (folder/(name+'.static.c')).write_bytes(native['native']['source'].encode())
    for key in ('before','after'):
        s = m['role_comparison']['trial']['shadow']
        (folder/('role_'+key+'.tir')).write_text(s['schedule_'+key+'_text'])
        (folder/('layout_'+key+'.tir')).write_text(tvm.ir.load_json(data[key]).script())
    print(out['binding'], flush=True)


if __name__ == '__main__':
    with ExitStack() as stack:
        traps = [stack.enter_context(patch.object(m, k, side_effect=AssertionError('control')))
                 for m, k in ((rv_snapshot_scope,'plan'), (rv_scope_text,'describe'))]
        run()
        assert not any(t.call_count for t in traps)
