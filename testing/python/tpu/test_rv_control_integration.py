# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Explicit snapshot controls beside, never inside, the native RV output."""
import os
from unittest.mock import patch

from test_rv_tail_integration import tail, observe
from test_rv_mixed_integration import WORK, compile_one, make, save
from tilelang.engine import rv_snapshot_check as audit, rv_snapshot_scope as scope


def config(actions, limit=None, mode='current', *, excluded=(), plans=256, **kw):
    cfg = tail(limit, mode, **kw)
    cfg['snapshot_study'] = dict(version=audit.VERSION, domain='synthetic_test',
        actions=actions, plans=plans, excluded=list(excluded),
        conditions=dict.fromkeys(audit.GUARDS, True))
    return cfg


def run():
    suites = {
        'main': [(2,'joint2',config(2,32832)), (5,'joint5',config(8,24640))],
        'reuse': [(3,'third',config(3,24640)), (4,'heldout',config(4,24640)),
                  (2,'chain2',config(4,32832,budget=320)), (6,'six',config(10,24640))],
        'cuts': [(5,'zero',config(0,24640)), (5,'partial',config(4,24640)),
                 (5,'spread',config(8,49216)), (2,'blocked',config(2,32832,excluded=[2])),
                 (2,'history',config(2,32832,'history'))],
        'gaps': [(2,'no_pool_over',config(2,1,tr=None)), (1,'one',config(2)), (2,'small',config(2,budget=192)),
                 (2,'empty',config(2,tr=None)), (2,'single',config(2,split=False,credits=1)),
                 (2,'limited',config(2,32832,plans=1)), (2,'unknown',config(2,32832,'unknown')),
                 (2,'pool',config(2,32832,tr=17)), (2,'recovered',config(2,32832))],
    }
    inputs = {}
    for n, label, cfg in suites[os.environ['RV_STUDY_SET']]:
        key = (n, label=='chain2')
        if key not in inputs:
            f = make(*key)
            ordinary = compile_one('off',f).kernel_source
            assert ordinary==compile_one('explain',f,rv_taskgraph='explain').kernel_source
            inputs[key] = f,ordinary
        f,ordinary = inputs[key]
        if label == 'no_pool_over':
            failed = compile_one(label,f,rv_taskgraph='explain',rv_mixed_preview=cfg)
            m = failed.rv_analysis['mixed_preview']
            save(WORK/(label+'.json'),m)
            assert not m.get('selected') and 'reference outside synthetic end limit' in str(m['diagnostics'])
            assert failed.kernel_source == ordinary
            continue
        if label == 'recovered':
            original = scope.plan

            def corrupt(*args):
                result = original(*args)
                result['controls'][-1]['right'] += 1
                return result

            with patch.object(scope,'plan',corrupt):
                failed = compile_one('corrupt',f,rv_taskgraph='explain',rv_mixed_preview=cfg)
                m = failed.rv_analysis['mixed_preview']
                save(WORK/'corrupt.json',m)
                assert not m.get('selected') and 'execution_export' not in m
                assert 'verification: INVALID' in str(m['diagnostics'])
                assert failed.kernel_source == ordinary
        m,r = observe(label,f,cfg,ordinary)
        result = m['snapshot']
        assert m['snapshot_check']=='MATCHED' and result['execution_allowed'] is False
        if label in ('zero','partial','joint2','joint5','spread','chain2','heldout','third','six'):
            assert result['status']=='CONDITIONAL'
            assert len(result['controls'])<=cfg['snapshot_study']['actions']
            assert len(result['before'])-len(result['after'])==len(result['controls'])//2
            if label != 'zero':
                assert result['removed']
        if label in ('history','empty','single','unknown','blocked','one','small'):
            assert not result['controls']
        if label == 'limited':
            assert not result['controls'] and result['status']=='BOUNDED'
        if 'text' in result:
            (WORK/label/'overlay.txt').write_text(result['text'])
        print(label,result['status'],result['eligible'],result.get('after'),flush=True)


if __name__ == '__main__':
    run()
