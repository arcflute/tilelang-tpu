# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Faults in native descriptions and in the final compiler-side consumer."""
import os
from copy import deepcopy
from unittest.mock import patch

from test_rv_order_integration import WORK, request, observe, reject, make, save, compile_one
import tvm
from tilelang.engine import rv_order
from tilelang.engine.rv_contracts import digest


def faults():
    f = make(2)
    c = compile_one('off', f).kernel_source
    cfg = request(32832, 'first')
    lookup = tvm._ffi.get_global_func
    failures = {}

    def intercept(name, *args, **kw):
        describe = lookup(name, *args, **kw)
        if name != 'target.describe.tilelang_rv_order_v1':
            return describe

        def wrapped(mod, target, image, events, calls, header, rows):
            if str(header['variant']) == 'G_pre':
                h = {str(k): str(v) for k, v in header.items()}
                table = [{str(k): str(v) for k, v in row.items()} for row in rows]
                for fault in ('assigned', 'rank', 'source', 'span', 'step', 'tr',
                              'wait', 'prefix', 'pool', 'omit', 'version', 'unexpected'):
                    body = deepcopy(table)
                    head = dict(h)
                    img = image
                    row = next(e for e in body if e['step']=='prepare')
                    if fault=='assigned':
                        img += ' '
                    elif fault=='omit':
                        body.pop()
                    elif fault in head:
                        head[fault] = 'unrelated'
                    else:
                        row[fault] = '9' if fault=='tr' else 'wrong'
                    try:
                        describe(mod,target,img,events,calls,tvm.runtime.convert(head),
                                 tvm.runtime.convert(body))
                    except Exception as exc:
                        assert 'invalid RV shadow input' in str(exc), exc
                        failures[fault] = str(exc).split('invalid RV shadow input')[-1][:128]
                        save(WORK/'native_faults.json',failures)
                    else:
                        raise AssertionError(fault)
            return describe(mod,target,image,events,calls,header,rows)
        return wrapped

    with patch.object(tvm._ffi,'get_global_func',intercept):
        first = observe('before', f, cfg, c)[0]['ordered']
    assert len(failures)==12
    generate = rv_order.describe

    def defective(*args):
        result = generate(*args)
        v = result['G_pre']
        native = v['native']
        reg = next(r['tr'] for r in v['instructions'] if r['step']=='prepare')
        old = native['source']
        native['source'] = old.replace('rvt_dma_ld('+reg+',','rvt_dma_ld(9,').replace(
            'rvt_tr('+reg+',','rvt_tr(9,')
        assert native['source'] != old
        for row in native['events']:
            if row.get('register')=='TR'+reg:
                row['register']='TR9'
        v['binding'] = digest([result['root'], v['header'], v['instructions'],
                               native, v['ledger'], v['runs']])
        save(WORK/'injection.json',v)
        return result
    with patch.object(rv_order,'describe',defective):
        reject('tamper', f, cfg, c, 'invalid ordered comparison')
    after = observe('recovered', f, cfg, c)[0]['ordered']
    for k in ('S_order','G_pre'):
        assert first[k]['native']==after[k]['native']


def boundaries():
    for n,label,option in [(1,'singleton',{}),(2,'no_pool',{'tr':None}),
                           (2,'bad_end',{}),(2,'unproved',{}),(2,'scope_requested',{})]:
        f = make(n)
        ordinary = compile_one('off', f).kernel_source
        cfg = request(16575 if label=='bad_end' else 32832, 'first', **option)
        if label=='unproved':
            cfg['order_study']['assumptions']['issue_preserves_prepared']=None
        if label=='scope_requested':
            cfg['scope_text']='unrequested'
        reject(label, f, cfg, ordinary, '')


if __name__=='__main__':
    if os.environ['RV_STUDY_SET']=='fault':
        faults()
    else:
        boundaries()
