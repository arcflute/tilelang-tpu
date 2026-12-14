# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Compiler-only real TIR. An unrequested controller must never run."""
import os
from contextlib import ExitStack
from unittest.mock import patch
from test_rv_mixed_integration import WORK, make, save, compile_one
from test_rv_tail_integration import tail, observe
from test_rv_prefix_integration import reject
from tilelang.engine import (rv_address_feedback, rv_mixed_prefix_check, rv_load_reference_check,
                             rv_role_layout_check, rv_order_check, rv_scope_text, rv_snapshot_scope,
                             rv_snapshot_check, rv_scope_text_check)


def request(end, route='reference', mode='current', **kw):
    cfg = tail(end, mode, **kw)
    cfg['address_study']['version'] = rv_address_feedback.PRUNED_VERSION
    params = dict(version=rv_order_check.VERSION, domain='synthetic_test', route=route)
    if route=='first':
        params['assumptions'] = dict.fromkeys(rv_order_check.GUARDS,True)
    return dict(cfg, prefix_study=rv_mixed_prefix_check.VERSION,
        load_reference=rv_load_reference_check.VERSION,
        role_study=dict(version=rv_role_layout_check.VERSION, attempts=4096,
                        replays=1, roles='inputs_and_output'),
        order_study=params)


def run():
    suite = os.environ['RV_STUDY_SET']
    cases = {'reference':[(2,'pair',32832),(5,'five',24640)]}
    cases.update(serial=[(2,'serial',32832)], first=[(2,'first',32832)],
                 main=[(2,'pair',32832),(5,'five',24640)],
                 cross=[(3,'three',24640),(2,'hole',24576)])
    with ExitStack() as stack:
        forbidden = [stack.enter_context(patch.object(module,name,side_effect=AssertionError(
            'unrequested controls'))) for module,name in (
                (rv_snapshot_scope,'plan'), (rv_snapshot_check,'check'),
                (rv_scope_text,'describe'), (rv_scope_text_check,'check'))]
        for n,label,cap in cases[suite]:
            f = make(n)
            c = compile_one('off',f).kernel_source
            assert compile_one('explain',f,rv_taskgraph='explain').kernel_source==c
            cfg = request(cap,suite if suite in ('reference','serial') else 'first')
            if label=='hole':
                cfg['reserved'] = [[8192,8256]]
            m,_ = observe(label,f,cfg,c)
            a = m['role_comparison']
            assert a['control']=='NOT_REQUESTED'
            assert all(not {'snapshot','native_scopes','scope_text_check','native'}.intersection(obj)
                       for obj in (m,a))
            result = m['ordered']
            assert result['control']=='NOT_REQUESTED'
            assert rv_order_check.reference(c,result['reference'],m['program'])==4*n
            (WORK/label/'reference.c').write_bytes(result['reference']['source'].encode())
            for key,file in [('schedule_source','role.c'),('schedule_before_text','role_before.tir'),
                             ('schedule_after_text','role_after.tir')]:
                (WORK/label/file).write_bytes(a['trial']['shadow'][key].encode())
            for key in ('S_order','G_pre'):
                if key in result:
                    v = result[key]
                    (WORK/label/(key+'.c')).write_bytes(v['native']['source'].encode())
                    assert v['ledger']['waits']==4*n-int(key=='G_pre')
                    print(key, v['ledger']['waits'], v['ledger']['flow']['active'],
                          {k:r['states'] for k,r in v['runs'].items()},flush=True)
            save(WORK/'sentinels.json',[p.call_count for p in forbidden])
            assert not any(p.call_count for p in forbidden)
            print(label,a['trial']['shadow']['actual_addresses'],flush=True)


if __name__=='__main__':
    run()
