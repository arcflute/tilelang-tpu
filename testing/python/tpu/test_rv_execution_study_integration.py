# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Opt-in real IR / guarded native integration via the compiler-only harness."""
from copy import deepcopy
import os
from unittest.mock import patch

from test_rv_address_study_integration import study
from test_rv_mixed_integration import WORK, check, compile_one, digest, make, outcome, save
from tilelang.engine import rv_execution_check as audit
from tilelang.engine.rv_issue_samples import VERSION


def request(mode='history', policy='geometry', limit=None, **kw):
    cfg = study('unknown', **kw)
    cfg['execution_study'] = dict(version=VERSION, mode=mode, policy=policy, max_end=limit)
    return cfg


def mutations(a, comparison, options, choice):
    for fault in ('plan', 'cost', 'scope', 'stale', 'bound', 'earlier', 'false', 'permission'):
        b, cc, out = deepcopy((a, comparison, choice))
        if fault=='plan':
            out['plan'] = digest('unrelated')
            for entity in [b]+cc['trials']:
                entity['plan_digest'] = out['plan']
        elif fault=='cost':
            out['scenarios']['current']['layouts'][1]['costs'][2] += 1
        elif fault=='scope':
            b['sampling']['plan'] = digest('other')
            b['conditional']['entity'] = digest(b['sampling'])
        elif fault=='stale':
            cc['trials'].reverse()
        elif fault=='bound':
            out['request']['max_end'] = 1
        elif fault=='earlier':
            cc['selected'] = 0
        elif fault=='false':
            out['selected'] = False
        else:
            out['execution_allowed'] = True
        assert audit.check_choice(b,cc,options,out)=='INVALID', fault


def run():
    restricted = request()
    restricted['reserved'] = [[8192,8256],[32768,32832]]
    suites = {
        'core': [(2,'study2',request()), (5,'study5',request()), (4,'heldout',request()),
                 (2,'chain2',request(budget=320)), (3,'third',request())],
        'policy': [(5,'compact',request(limit=32832)), (5,'tight',request(limit=16576)),
                   (5,'neutral',request(policy='dependency')), (2,'current',request('current','dependency')),
                   (2,'unknown',request('unknown')), (2,'alternate',request(tr=17))],
        'edge': [(1,'one',request()), (2,'restricted',restricted), (2,'small',request(budget=192)),
                 (2,'empty',request(tr=None)), (2,'single',request(split=False,credits=1)),
                 (2,'bounded',request(tries=1)), (2,'before',request()), (2,'recovered',request())],
    }
    inputs = {}
    seen = {}
    for n,label,cfg in suites[os.getenv('RV_STUDY_SET','core')]:
        key = n,label=='chain2'
        if key not in inputs:
            f = make(*key)
            ordinary = compile_one('off',f).kernel_source
            assert ordinary==compile_one('explain',f,rv_taskgraph='explain').kernel_source
            inputs[key] = f,ordinary
        f,ordinary = inputs[key]
        if label=='recovered':
            for fault in ('rv_execution_layout.choose','rv_execution_check.check_choice'):
                with patch('tilelang.engine.'+fault,side_effect=ValueError('injected '+fault)):
                    product = compile_one('failed',f,rv_taskgraph='explain',rv_mixed_preview=cfg)
                    bad = product.rv_analysis['mixed_preview']
                    save(WORK/(fault+'.json'),bad)
                    assert product.kernel_source==ordinary and not bad.get('selected')
                    assert 'injected' in str(bad['diagnostics'])
        graph,a = outcome(label,f,cfg,ordinary)
        m = graph['mixed_preview']
        cc,choice = m['address_comparison'],m['execution_choice']
        assert cc['selected']=='baseline' and choice['real']=='retain_native'
        for i,r in enumerate(cc['trials']):
            s = r['shadow']
            assert s['schedule_source'].startswith(check.MIXED_GUARD)
            assert s['actual_addresses']!=a['shadow']['actual_addresses']
            for k in ('events','bindings','load_tr'):
                assert s['rebound_plan'][k]==a['shadow']['rebound_plan'][k]
            (WORK/label/f'trial{i}.c').write_text(s['schedule_source'])
            (WORK/label/f'trial{i}.tir').write_text(s['schedule_after_text'])
        for row in [a]+cc['trials']:
            if 'sampling' in row:
                assert row['conditional_check']=='MATCHED'
                assert row['staged']['status']=='VALID_UNDER_CONTRACT'
        sel = choice['selected']
        chosen = a if sel=='baseline' else cc['trials'][sel]
        code = chosen['shadow']['schedule_source']
        (WORK/label/'chosen.c').write_text(code)
        if 'chosen' in choice:
            picked = choice['chosen']
            assert picked['text']==digest(code) and picked['layout']==digest(chosen['shadow']['schedule_after_address'])
        print(label,sel,choice['reason'],choice.get('chosen',{}).get('costs'),flush=True)
        if label=='study2':
            mutations(a,cc,cfg['execution_study'],choice)
        if label in ('study2','study5','compact','heldout','third'):
            assert sel!='baseline'
        if label in ('tight','neutral','unknown','current','bounded'):
            assert sel=='baseline'
        if label=='bounded':
            assert cc['study']['limited'] and cc['study']['attempts']==1
        if label=='recovered':
            assert seen['before']==code
        seen[label] = code


if __name__=='__main__':
    run()
