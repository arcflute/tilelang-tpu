# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Run through the isolated compiler-only bootstrap, never import the SDK."""
import os
from unittest.mock import patch

from test_rv_descriptor_integration import opts
from test_rv_mixed_integration import compile_one, make, outcome, save, WORK, check, digest
from tilelang.engine import rv_address_feedback as feedback


def study(mode='history', tries=4096, tr=11, **kw):
    return opts(tr, address_study=dict(version=feedback.VERSION, mode=mode, attempts=tries,
                                      replays=2), **kw)


def run():
    excluded = study()
    excluded['reserved'] = [[8192,8256],[32768,32832]]
    suites = {
        'pilot': [(2,'pilot',study())],
        'main': [(2,'study2',study()),(5,'study5',study()),(4,'heldout',study()),
                 (2,'chain2',study(budget=320))],
        'limits': [(1,'one',study()),(2,'restricted',excluded),(2,'small',study(budget=192)),
                   (2,'empty',study(tr=None)),(2,'single',study(split=False,credits=1)),
                   (2,'bounded',study(tries=1))],
        'switch': [(2,'current',study('current')),(2,'snapshot',study('snapshot',tr=17)),
                   (2,'unknown',study('unknown')),(2,'before',study()),(2,'recovered',study())],
    }
    inputs = {}
    observed = {}
    for n,label,cfg in suites[os.getenv('RV_STUDY_SET','pilot')]:
        key = n,label=='chain2'
        if key not in inputs:
            f = make(*key)
            ordinary = compile_one('off',f).kernel_source
            assert ordinary == compile_one('explain',f,rv_taskgraph='explain').kernel_source
            inputs[key] = f,ordinary
        f,ordinary = inputs[key]
        if label=='recovered':
            with patch('tilelang.engine.rv_address_feedback.propose',
                       side_effect=ValueError('injected address identity error')):
                artifact = compile_one('failed',f,rv_taskgraph='explain',rv_mixed_preview=cfg)
                bad = artifact.rv_analysis['mixed_preview']
                save(WORK/'FAILURE.json',bad)
                assert artifact.kernel_source==ordinary and not bad.get('selected')
                assert 'injected' in str(bad['diagnostics'])
        g,a = outcome(label,f,cfg,ordinary)
        result = g['mixed_preview']['address_comparison']
        d = result.get('study',{})
        variants = []
        for i,item in enumerate(result['trials']):
            s, base = item['shadow'], a['shadow']
            assert s['schedule_source'].startswith(check.MIXED_GUARD)
            assert s['schedule_source'] != base['schedule_source']
            assert s['actual_addresses'] != base['actual_addresses']
            assert item['staged']['status']=='VALID_UNDER_CONTRACT'
            assert item['staged']['case']['groups']==a['staged']['case']['groups']
            assert item['physical']['identity']!=a['physical']['identity']
            assert item['actual_mapping']['plan']==digest(s['rebound_plan'])
            for k in ('events','bindings','load_tr'):
                assert s['rebound_plan'][k]==base['rebound_plan'][k]
            for k in ('current','snapshot'):
                assert [r[k] for r in item['dependency']['issues']]==[r[k] for r in a['dependency']['issues']]
            assert s['actual_addresses']==d['finalists'][i]
            (WORK/label/f'trial{i}.c').write_text(s['schedule_source'])
            (WORK/label/f'trial{i}.tir').write_text(s['schedule_after_text'])
            variants.append(s['schedule_source'])
        print(label,result['reason'],d.get('attempts'),d.get('limited'),d.get('finalists'),flush=True)
        if label in ('pilot','study2','study5','heldout','before','recovered'):
            assert result['selected']==0 and variants
        if label in ('unknown','snapshot','current'):
            assert result['selected']=='baseline' and variants
        if label=='bounded':
            assert d['attempts']==1 and d['limited']
        if label=='recovered':
            assert observed['before']==variants
        observed[label] = variants


if __name__=='__main__':
    run()
