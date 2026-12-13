# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Compare shortlisted real replay outputs to the unchanged ordinary kernel."""
import os

from test_rv_execution_study_integration import request
from test_rv_mixed_integration import WORK, compile_one, digest, make, outcome, save
from tilelang.engine import rv_address_feedback as feedback


def tail(limit=None, mode='current', policy='geometry', replays=2, **kw):
    cfg = request(mode, policy, limit, **kw)
    cfg['address_study'].update(version=feedback.TAIL_VERSION, max_end=limit, replays=replays)
    return cfg


def observe(label, f, cfg, ordinary):
    g, ref = outcome(label, f, cfg, ordinary)
    m = g['mixed_preview']
    c, x = m['address_comparison'], m['execution_export']
    selected = m['execution_choice']['selected']
    entity = ref if selected == 'baseline' else c['trials'][selected]
    assert x['selected'] == selected and x['entity'] == digest(entity)
    assert x['protected_text'] == entity['shadow']['schedule_source']
    assert x['allocated_ir'] == entity['shadow']['schedule_after_address']
    (WORK/label/'chosen.c').write_text(x['protected_text'])
    for i, t in enumerate(c['trials']):
        (WORK/label/f'trial{i}.c').write_text(t['shadow']['schedule_source'])
        (WORK/label/f'trial{i}.tir').write_text(t['shadow']['schedule_after_text'])
        for k in ('events','bindings','load_tr'):
            assert t['shadow']['rebound_plan'][k] == ref['shadow']['rebound_plan'][k]
    if 'study' in c:
        study = c['study']
        assert study['attempts'] <= cfg['address_study']['attempts']
        assert len(c['trials']) <= cfg['address_study']['replays']
        for t in c['trials']:
            a = t['shadow']
            limit = cfg['execution_study']['max_end']
            assert limit is None or all(v+b['size'] <= limit for v,b in
                                          zip(a['actual_addresses'],a['native_problem']['buffers']))
    print(label, selected, x['positions'], m['execution_choice'].get('chosen',{}).get('costs'),flush=True)
    return m, entity


def run():
    reserved = tail(32832)
    reserved['reserved'] = [[32768,32832]]
    suites = {
        'pilot': [(2,'cap2',tail(32832)), (5,'cap5',tail(24640))],
        'limits': [(2,'minus',tail(32831)), (2,'tight',tail(16576)), (2,'reserved',reserved),
                   (2,'one_try',tail(32832,tries=1)), (2,'one_replay',tail(32832,replays=1)),
                   (2,'below',tail(16575)), (2,'back',tail(32832,policy='dependency'))],
    }
    inputs = {}
    for n, label, cfg in suites[os.environ['RV_STUDY_SET']]:
        if n not in inputs:
            f = make(n,False)
            ordinary = compile_one('off',f).kernel_source
            assert ordinary == compile_one('explain',f,rv_taskgraph='explain').kernel_source
            inputs[n] = f,ordinary
        f,ordinary = inputs[n]
        if label == 'below':
            art = compile_one(label,f,rv_taskgraph='explain',rv_mixed_preview=cfg)
            rejected = art.rv_analysis['mixed_preview']
            save(WORK/(label+'.json'),rejected)
            assert art.kernel_source == ordinary and not rejected.get('selected')
            assert 'reference outside' in str(rejected['diagnostics'])
            continue
        m, entity = observe(label,f,cfg,ordinary)
        if label in ('cap2','cap5','one_replay'):
            assert m['execution_choice']['selected'] != 'baseline'
        if label == 'one_try':
            assert m['address_comparison']['study']['limited']
        if label == 'back':
            assert m['execution_choice']['selected'] == 'baseline'


if __name__ == '__main__':
    run()
