# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Opt-in compiler-only tests. No model or device permissions."""
import os
from copy import deepcopy
from unittest.mock import patch

from test_rv_mixed_integration import (make, compile_one, options, outcome, save, WORK,
                                       tvm, TARGET, schedule, check, check_result, digest)


def opts(tr=11, split=True, budget=256, **kw):
    pool = dict(version='synthetic-load-tr-v1', registers=[] if tr is None else [tr],
                excluded=[], reserved=[], occupied=[])
    for k in ('occupied','reserved','excluded'):
        if k in kw:
            pool[k] = kw.pop(k)
    if split:
        kw['class_limits'] = dict(tensor_dma=1,tensor_arithmetic=1)
    return options('P0', budget, adaptive=True, descriptor_pool=pool, **kw)


def ffi(g, a):
    m = g['mixed_preview']
    s = a['shadow']
    mod = tvm.ir.load_json(s['schedule_after_address'])
    table = schedule.source_calls(mod, s['allocated_facts'], m['program'])
    events = s['native_descriptor']
    index = next(i for i,e in enumerate(events) if e.get('load_tr') == '11')
    results = {}
    for label, key, value in [('iteration','iteration','[]'),('origin','origin','unknown'),
            ('pool','pool','synthetic-load-tr-v1:19'),('span','span','stale'),
            ('different','load_tr','17'), ('tr9','load_tr','9'), ('split','load_tr','9'),
            ('ordinal','source_ordinal','0'),('direction','load_tr','0'),
            ('duplicated',None,None),('v1',None,None),('recovery',None,None)]:
        desc = deepcopy(events)
        calls = list(table)
        if label == 'duplicated':
            calls[0] = calls[1]
        if key:
            desc[index][key] = value
            if label != 'split':
                desc[index+1][key] = value
        name = 'target.describe.tilelang_rv_mixed_shadow_' + ('v1' if label == 'v1' else 'v2')
        fn = tvm._ffi.get_global_func(name)
        try:
            out = fn(mod,tvm.target.Target(TARGET),tvm.runtime.convert(desc),tvm.runtime.convert(calls))
        except Exception as exc:
            results[label] = dict(status='INVALID', reason=str(exc))
        else:
            results[label] = dict(status='observed',same=str(out['source'])==s['schedule_source'])
        save(WORK/'FFI.json',results)
    assert results.pop('recovery') == dict(status='observed',same=True)
    assert all(x['status']=='INVALID' for x in results.values()), list(
        k for k,v in results.items() if v['status']!='INVALID')


def run():
    suites = {
        'pilot': [(2,'trial',opts())],
        'main': [(n, label+str(n), args) for n in (2,5)
                 for label,args in [('pool',opts()), ('empty',opts(None)), ('dual',opts(split=False))]],
        'edge': [(1,'one',opts()),(4,'heldout',opts()),(2,'chain2',opts(budget=320)),
                 (5,'tight',opts(budget=192)),(2,'serial',opts(split=False,credits=1)),
                 (2,'limited',opts(attempts=1))],
        'identity': [(2,'reserved',opts(reserved=[11])),(2,'occupied',opts(occupied=[11])),
                     (2,'other',opts(17)),(2,'same',opts()),(2,'again',opts())],
    }
    suite = os.getenv('RV_DESCRIPTOR_SET','pilot')
    inputs = {}
    outputs = {}
    for n,label,cfg in suites[suite]:
        key = n,label=='chain2'
        if key not in inputs:
            f = make(*key)
            base = compile_one('off',f).kernel_source
            assert compile_one('explain',f,rv_taskgraph='explain').kernel_source == base
            inputs[key] = f,base
        f,base = inputs[key]
        if label == 'same':
            # Failure after a legal invocation in the other pool. The next
            # legal request must start with pristine inputs and emitter state.
            with patch('tilelang.engine.rv_descriptor_check.check_native',
                       side_effect=ValueError('injected binding error')):
                fault = compile_one('fault',f,rv_taskgraph='explain',rv_mixed_preview=cfg)
            bad = fault.rv_analysis['mixed_preview']
            assert fault.kernel_source == base and not bad.get('selected')
            assert bad['attempts'][0]['status']=='CHECK_FAILED'
            save(WORK/'FAULT.json',bad)
        g,a = outcome(label,f,cfg,base)
        s = a['shadow']
        if label in ('trial','same'):
            ffi(g,a)
        outputs[label] = s['schedule_source']
        if label == 'again':
            assert outputs['again'] == outputs['same'] != outputs['other']
            assert s['rebound_plan']['load_tr']
        if label in ('pool2','pool5','chain2','heldout'):
            assert a['measured']['cross'] > 0 and s['kind'].endswith('V2')
            assert not any(r['fields'] for r in a['staged']['reuse'])
            assert not g['mixed_preview']['baseline_selected']
        if label in ('empty2','empty5','reserved','occupied','serial','limited','one'):
            assert not s['rebound_plan'].get('load_tr')
        assert a['measured']['peak_by_class']['tensor_dma'] <= 1
        assert a['staged']['status']=='VALID_UNDER_CONTRACT'
        assert s['kind'].endswith('V2' if s['rebound_plan'].get('load_tr') else 'V1')
        print(label,a['measured']['waits'],a['measured']['cross'],a['staged']['states'],
              a['staged']['transitions'],s['rebound_plan'].get('load_tr'),flush=True)


if __name__ == '__main__':
    run()
