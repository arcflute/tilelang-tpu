# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""CPU-only anchored layouts. Reuse the exact native assignment and guards."""
import os
from test_rv_load_reference_integration import config, inputs, study, WORK, reject
from tilelang.engine.rv_role_layout_check import VERSION


def request(actions, cap, *, partial=False, attempts=4096, **kw):
    return dict(config(actions,cap,plans=128,**kw),role_study=dict(
        version=VERSION, attempts=attempts, replays=1,
        roles='inputs' if partial else 'inputs_and_output'))


def check(label, f, c, cfg):
    m = study(label,f,c,cfg)
    a = m['role_comparison']
    print('role',label,a['status'],a['proposals'],a['replays'],a['study']['rejected'],flush=True)
    assert a['proposals']<=4096 and a['replays']<=4
    if 'trial' not in a:
        assert a['status'] in ('BOUNDED','NO_MATCH') and 'native' not in a
        return a
    t = a['trial']
    sh = t['shadow']
    orig = m['execution_export']
    assert t['real_check']['status']=='UNKNOWN' and t['plan_digest']==m['selected']
    assert sh['schedule_source']==a['export']['protected_text']
    assert sh['schedule_after_address']==a['export']['allocated_ir']
    assert t['staged']['status']=='VALID_UNDER_CONTRACT'
    for src,j,addr in a['options']['equalities']:
        assert t['staged']['case']['issued'][src]['dest']=='L'+str(addr)
        assert sh['actual_addresses'][j]==addr
    for key,file in [('schedule_before_text','role_before.tir'),
                     ('schedule_after_text','role_after.tir'),('schedule_source','role.c')]:
        (WORK/label/file).write_bytes(sh[key].encode())
    if 'native' in a:
        assert a['snapshot']['status']=='CONDITIONAL'
        (WORK/label/'role_scoped.c').write_bytes(a['native']['source'].encode())
    print('assigned',sh['actual_addresses'],a['snapshot'].get('after'),flush=True)
    assert orig['allocated_ir']!=a['export']['allocated_ir']
    return a


def run():
    suites = {
        'pair': [(2,'plain',request(0,32832)), (2,'open',request(2,32832))],
        'five': [(5,'cut'+str(k),request(k,24640)) for k in (0,4,8)],
        'cross': [(n,'length'+str(n),request(4,24640)) for n in (3,4,6)],
        'limits': [(2,'partial',request(2,32832,partial=True)), (2,'minus',request(2,32831)),
                   (2,'one',request(2,32832,attempts=1)), (2,'reserve',request(2,24576)),
                   (2,'blocked',request(2,32832)), (2,'history',request(2,32832,mode='history')),
                   (2,'unknown',request(2,32832,mode='unknown'))],
    }
    products, seen = {}, []
    suite = os.environ['RV_STUDY_SET']
    if suite=='reserved_and_modes':
        suites[suite] = [row for row in suites['limits'] if row[1] in ('blocked','history','unknown')]
    for n,label,cfg in suites[suite]:
        if n not in products:
            products[n] = inputs(n)
        f,c = products[n]
        if label=='reserve':
            cfg['reserved'] = [[8192,8256]]
        if label=='blocked':
            cfg['reserved'] = [[64,128]]
            # This interval cuts the serial control itself. No role trial may
            # be admitted when the independent reference cannot be established.
            reject(label,f,cfg,c,'unverified per-operation control')
            continue
        a = check(label,f,c,cfg)
        seen.append(a)
        if label=='one':
            assert a['status']=='BOUNDED'
        if label in ('history','unknown'):
            assert 'native' not in a
    if suite in ('pair','five'):
        assert len({a['export']['protected_text'] for a in seen})==1
        assert len({a['native']['source'] for a in seen})==len(seen)


if __name__=='__main__':
    run()
