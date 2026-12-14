# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Compiler-only original-order control using a selected role assignment."""
from contextlib import ExitStack
from copy import deepcopy
import os
from unittest.mock import patch

from test_rv_desc_integration import (WORK, make, save, compile_one, observe, options,
                                      rv_snapshot_scope, rv_scope_text, rv_snapshot_check,
                                      rv_scope_text_check, tvm)
from tilelang.engine import rv_order_layout, rv_order_layout_check
from tilelang.engine.rv_contracts import digest


def request(end, **kw):
    return dict(options(end, **kw), layout_study=rv_order_layout_check.VERSION)


def run(n, label, end, hole=False):
    f = make(n)
    ordinary = compile_one('off', f).kernel_source
    assert compile_one('explain', f, rv_taskgraph='explain').kernel_source == ordinary
    cfg = request(end)
    if hole:
        cfg['reserved'] = [[8192,8256]]
    m, _ = observe(label, f, cfg, ordinary)
    out = m['serial_layout']
    assert out['status'] == 'OBSERVED', out.get('reason')
    folder = WORK/label
    result = out['result']
    new = result['material']
    checks = result['evidence']
    s = m['role_comparison']['trial']['shadow']
    assert checks['addresses'] == s['actual_addresses'] and checks['total_replays'] <= 4
    assert len(checks['packets']['inversions']) == 2*(n-1)
    assert checks['stage']['exhaustive'] and len(new['instructions']) == n*4
    for key in ('before', 'after'):
        (folder/('role_'+key+'.tir')).write_text(s['schedule_'+key+'_text'])
    for name, source in [('S_layout', new['native']['source']), ('role', s['schedule_source']),
                         ('reference', m['ordered']['reference']['source'])]:
        (folder/(name+'.c')).write_bytes(source.encode())
    for key in ('S_desc', 'G_pre', 'S_order'):
        (folder/(key+'.c')).write_bytes(m['ordered'][key]['native']['source'].encode())
    for key in ('before','after'):
        (folder/('layout_'+key+'.tir')).write_text(tvm.ir.load_json(new[key]).script())
    print(label, checks['addresses'], checks['flow']['active'], flush=True)


def faults():
    f = make(2)
    c = compile_one('off', f).kernel_source
    cfg = request(32832)
    lookup = tvm._ffi.get_global_func
    failures = {}

    def intercept(name, *args, **kw):
        fn = lookup(name, *args, **kw)
        if name != 'target.describe.tilelang_rv_serial_layout_v1':
            return fn

        def native(mod, target, image, events, calls, header, rows):
            for fault in ('source', 'tr', 'prefix', 'wait', 'span', 'step', 'image', 'omit',
                          'pool', 'variant', 'route', 'version', 'emission', 'legacy'):
                h = {str(k):str(v) for k,v in header.items()}
                table = [{str(k):str(v) for k,v in row.items()} for row in rows]
                desc = [{str(k):str(v) for k,v in row.items()} for row in events]
                invoke, raw = fn, image
                if fault == 'legacy':
                    invoke = lookup('target.describe.tilelang_rv_order_v1')
                elif fault == 'image':
                    raw += ' '
                elif fault == 'omit':
                    table.pop()
                elif fault == 'emission':
                    desc[2]['covers'] = '1'
                elif fault in h:
                    h[fault] = 'S_order' if fault == 'variant' else 'invalid'
                else:
                    table[0][fault] = '11' if fault == 'tr' else 'invalid'
                try:
                    invoke(mod, target, raw, tvm.runtime.convert(desc), calls,
                           tvm.runtime.convert(h), tvm.runtime.convert(table))
                except Exception as exc:
                    assert 'invalid RV' in str(exc), exc
                    failures[fault] = str(exc).split('invalid RV')[-1][:100]
                    save(WORK/'native_faults.json', failures)
                else:
                    raise AssertionError(fault)
            return fn(mod, target, image, events, calls, header, rows)
        return native

    with patch.object(tvm._ffi, 'get_global_func', intercept):
        good = observe('before', f, cfg, c)[0]
    assert len(failures) == 14 and good['serial_layout']['status'] == 'OBSERVED'
    generate = rv_order_layout.describe

    def damaged(target, spec, anchor, ordered, options, *args):
        result = generate(target, spec, anchor, ordered, options, *args)
        data = result['material']
        data['native'] = deepcopy(ordered['S_order']['native'])
        result['evidence']['packets']['text'] = digest(data['native']['source'])
        result['binding'] = digest([spec,anchor,ordered,options,data,result['evidence']])
        return result

    with patch.object(rv_order_layout, 'describe', damaged):
        bad = observe('tamper', f, cfg, c)[0]
        out = bad['serial_layout']
        assert out['status']=='INVALID' and 'result' not in out and out['charges']['replays']==1
        assert bad['ordered']['S_order']['native']==good['ordered']['S_order']['native']
    recovered = observe('recovered', f, cfg, c)[0]
    assert (recovered['serial_layout']['result']['material']['native']
            == good['serial_layout']['result']['material']['native'])


def limits():
    results = {}
    for label, f, cfg in [('once',make(1),request(32832)),
                          ('chain',make(2,True),request(32832,budget=320)),
                          ('budget',make(2),request(32832))]:
        if label == 'budget':
            cfg['role_study']['attempts'] = 1
        c = compile_one('off', f).kernel_source
        a = compile_one(label, f, rv_taskgraph='explain', rv_mixed_preview=cfg)
        assert a.kernel_source == c
        m = a.rv_analysis['mixed_preview']
        results[label] = [m['status'],m['diagnostics'],m.get('serial_layout'),
                          m.get('role_charges')]
        save(WORK/'limits.json',results)
        contrast = m['serial_layout']
        assert 'result' not in contrast and not contrast['execution_allowed']
        assert contrast['status'] == ('UNSUPPORTED' if label == 'once' else 'BOUNDED')
        if label != 'once':
            assert m['status']=='MIXED_SHADOW_OBSERVED' and m['selected']


if __name__ == '__main__':
    suite = os.environ['RV_STUDY_SET']
    with ExitStack() as stack:
        denied = [stack.enter_context(patch.object(m, k, side_effect=AssertionError('controls')))
                  for m, k in ((rv_snapshot_scope,'plan'),(rv_snapshot_check,'check'),
                               (rv_scope_text,'describe'),(rv_scope_text_check,'check'))]
        if suite == 'fault':
            faults()
        elif suite == 'limits':
            limits()
        for args in {'fault': [], 'limits': [], 'pilot': [(2,'pair',32832)], 'main': [(2,'pair',32832),(5,'five',24640)],
                     'cross': [(3,'three',24640),(2,'hole',24576,True)]}[suite]:
            run(*args)
        save(WORK/'sentinels.json',[p.call_count for p in denied])
        assert not any(p.call_count for p in denied)
