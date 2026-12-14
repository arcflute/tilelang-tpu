# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Compiler-only, single retained TR and one issue per drain."""
from contextlib import ExitStack
from copy import deepcopy
import os
from unittest.mock import patch

from test_rv_order_integration import WORK, request, observe, reject, make, save, compile_one
import tvm
from tilelang.engine import (rv_order, rv_order_check as check, rv_snapshot_scope,
                             rv_snapshot_check, rv_scope_text, rv_scope_text_check)
from tilelang.engine.rv_contracts import digest


def options(cap, compare=True, **kw):
    cfg = request(cap, 'serial', **kw)
    route = 'compare' if compare else 'descriptor'
    assumptions = dict.fromkeys(check.GUARDS if compare else check.SERIAL_GUARDS, True)
    cfg['order_study'].update(version=check.DESCRIPTOR_VERSION, route=route,
                              assumptions=assumptions)
    return cfg


def run_case(n, label, cap, tr=11, compare=True):
    f = make(n)
    c = compile_one('off', f).kernel_source
    assert compile_one('explain', f, rv_taskgraph='explain').kernel_source == c
    cfg = options(cap, compare, tr=tr)
    if label == 'hole':
        cfg['reserved'] = [[8192, 8256]]
    m, _ = observe(label, f, cfg, c)
    result = m['ordered']
    assert result['control'] == 'NOT_REQUESTED' and ('G_pre' in result) == compare
    assert check.reference(c, result['reference'], m['program']) == 4*n
    (WORK/label/'reference.c').write_bytes(result['reference']['source'].encode())
    s = m['role_comparison']['trial']['shadow']
    for key,file in [('schedule_source','role.c'), ('schedule_before_text','role_before.tir'),
                     ('schedule_after_text','role_after.tir')]:
        (WORK/label/file).write_bytes(s[key].encode())
    for key in ('S_order', 'S_desc', 'G_pre'):
        if key in result:
            v = result[key]
            (WORK/label/(key+'.c')).write_bytes(v['native']['source'].encode())
            assert v['ledger']['waits'] == 4*n-int(key == 'G_pre')
            assert v['ledger']['peak'] == 1+int(key == 'G_pre')
            assert v['runs']['free']['exhaustive']
    delta = result['contrast']
    assert delta['register'] == str(tr) and len(delta['changed_lines']) == 2
    assert (delta['late'] == 'ONE_WAIT_BOUNDARY') == (n == 2)
    print(label, s['actual_addresses'], delta['late'], delta['pre'], flush=True)


def faults():
    f = make(2)
    c = compile_one('off', f).kernel_source
    cfg = options(32832, False)
    lookup = tvm._ffi.get_global_func
    failures = {}

    def intercept(name, *args, **kw):
        describe = lookup(name, *args, **kw)
        if name != 'target.describe.tilelang_rv_serial_descriptor_v1':
            return describe

        def wrapped(mod, target, image, events, calls, header, rows):
            h = {str(k): str(v) for k,v in header.items()}
            table = [{str(k): str(v) for k,v in row.items()} for row in rows]
            for fault in ('assigned', 'prefix', 'wait', 'step', 'tr', 'span', 'source',
                          'rank', 'route', 'pool', 'version', 'variant', 'omit', 'legacy'):
                body, head, img, native = deepcopy(table), dict(h), image, describe
                row = next(e for e in body if e['step'] == 'rename')
                if fault == 'assigned':
                    img += ' '
                elif fault == 'omit':
                    body.pop()
                elif fault == 'legacy':
                    native = lookup('target.describe.tilelang_rv_order_v1')
                elif fault in head:
                    head[fault] = 'G_pre' if fault == 'variant' else 'wrong'
                else:
                    row[fault] = {'step':'prepare', 'tr':'9'}.get(fault,'wrong')
                try:
                    native(mod, target, img, events, calls,
                           tvm.runtime.convert(head), tvm.runtime.convert(body))
                except Exception as exc:
                    assert 'invalid RV' in str(exc), exc
                    failures[fault] = str(exc).split('invalid RV')[-1][:110]
                    save(WORK/'native_faults.json', failures)
                else:
                    raise AssertionError(fault)
            return describe(mod, target, image, events, calls, header, rows)
        return wrapped

    with patch.object(tvm._ffi, 'get_global_func', intercept):
        before = observe('before', f, cfg, c)[0]['ordered']
    assert len(failures) == 14
    generate = rv_order.describe

    def defective(*args):
        out = generate(*args)
        wrong = deepcopy(out['S_order'])
        wrong['header'].update(variant='S_desc', version=check.DESCRIPTOR_VERSION)
        wrong['binding'] = digest([out['root']] + [wrong[k] for k in
                                   ('header','instructions','native','ledger','runs')])
        out['S_desc'] = wrong
        out['contrast']['changed_lines'] = []
        return out

    with patch.object(rv_order, 'describe', defective):
        reject('tamper', f, cfg, c, 'invalid ordered comparison')
    after = observe('recovered', f, cfg, c)[0]['ordered']
    assert before['S_desc']['native'] == after['S_desc']['native']


if __name__ == '__main__':
    suite = os.environ['RV_STUDY_SET']
    with ExitStack() as stack:
        sentinels = [stack.enter_context(patch.object(module, name,
                     side_effect=AssertionError('unexpected controller'))) for module, name in (
                         (rv_snapshot_scope,'plan'), (rv_snapshot_check,'check'),
                         (rv_scope_text,'describe'), (rv_scope_text_check,'check'))]
        if suite == 'fault':
            faults()
        else:
            for args in {'pilot': [(2,'pair',32832)],
                         'main': [(2,'pair',32832),(5,'five',24640)],
                         'cross': [(3,'three',24640),(2,'hole',24576),(2,'alternate',32832,17,False)]
                         }[suite]:
                run_case(*args)
        save(WORK/'sentinels.json',[p.call_count for p in sentinels])
        assert not any(p.call_count for p in sentinels)
