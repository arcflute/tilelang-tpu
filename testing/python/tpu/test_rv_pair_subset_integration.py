# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Opt-in compiler-only integration. All emitted subset texts are unconditionally guarded."""
from contextlib import ExitStack
from copy import deepcopy
import os
from unittest.mock import patch

from test_rv_order_integration import request, WORK, observe, make, compile_one, save
from tilelang.engine import rv_order_check as order, rv_pair_subset as producer
from tilelang.engine import rv_snapshot_scope, rv_scope_text


def policy(pattern, budget, credits=2):
    sites = [dict(disjoint_state=True, progress=True, late_write_safe=c!='X',
                  edge=dict(F='free', B='read', U='unknown', X='free')[c]) for c in pattern]
    return dict(uses=budget, credits=credits, sites=sites, lifetime=(
        'none' if not budget else 'once' if budget == 1 else 'per_group'))


def options(end, n, tr=11, frontier=True):
    opts = request(end, 'serial', tr=tr)
    pats = ['F'*n, 'B'*n, 'U'*n]
    if n == 4:
        pats.extend(['BFBF', 'FUBX', 'UUUF'])
    policies = [policy(p, k) for p in pats for k in sorted({0,1,n})]
    policies.append(policy('F'*n, n, 1))
    if n == 1:
        # Separate profiles for one use and the reusable counterfactuals.
        policies.extend([dict(policy(p,1), lifetime='per_group') for p in ('F','B')])
    opts['subset_study'] = dict(version=producer.VERSION, domain='synthetic_test',
        serial=dict.fromkeys(order.SERIAL_GUARDS,True), frontier=frontier, policies=policies)
    return opts


def one(n, label, end, tr=11, frontier=True):
    cfg = options(end, n-1, tr, frontier)
    if label == 'hole':
        cfg['reserved'] = [[8192,8256]]
    f = make(n)
    ordinary = compile_one('off', f).kernel_source
    assert ordinary == compile_one('explain', f, rv_taskgraph='explain').kernel_source
    m, _ = observe(label, f, cfg, ordinary)
    study = m['pair_subset']
    assert study['status']=='OBSERVED', study.get('reason')
    assert 'G_pre' not in m['ordered'] and not study['execution_allowed']
    shadow = m['role_comparison']['trial']['shadow']
    folder = WORK/label
    for key, file in [('schedule_source','role.c'), ('schedule_before_text','role_before.tir'),
                      ('schedule_after_text','role_after.tir')]:
        (folder/file).write_text(shadow[key])
    if frontier:
        assert len(study['units']) == 2**(n-1)
    for bits, unit in study['units'].items():
        text = unit['native']['source']
        assert text.startswith('#error ') and '__tilelang_shadow_scope' not in text
        assert study['checked'][bits]['waits'] == 4*n-bits.count('1')
        assert unit['runs']['free']['completion_orders'] == 2**bits.count('1')
        if 'blocked' in unit['runs']:
            assert unit['runs']['blocked']['completion_orders'] == 1
        (folder/('subset_'+bits+'.c')).write_text(text)
    assert study['units']['0'*(n-1)]['native'] == m['ordered']['S_order']['native']
    print(label,shadow['actual_addresses'],len(study['units']),flush=True)
    return m


def negatives():
    from test_rv_mixed_integration import tvm
    from tilelang.engine.rv_contracts import digest
    program = make(2)
    raw = compile_one('off',program).kernel_source
    base = options(32832,1,frontier=False)
    emit = producer._emit
    invalid = []

    def malformed(*a):
        if a[-2]['mask'] == '1' and not invalid:
            for name in ('generation','prefix','negative','omitted','late','repeat','pool',
                         'route','credits','order','type','reserved','span','mask','lifetime',
                         'wrong_lifetime','unused_claim'):
                table, head, rows = deepcopy((a[3],a[5],a[6]))
                pair = next(i for i,r in enumerate(rows) if r['step']=='late')
                if name == 'wrong_lifetime':
                    head['lifetime'] = 'per_group'
                elif name == 'unused_claim':
                    head['uses'] = '0'
                elif name == 'generation':
                    rows[pair]['generation'] = '2'
                elif name == 'prefix':
                    rows[pair+1]['prefix'] = '0'
                elif name == 'negative':
                    rows[pair]['rank'] = '-1'
                elif name == 'omitted':
                    rows.pop()
                elif name == 'late':
                    rows[pair]['step'] = 'prepare'
                elif name == 'repeat':
                    table.insert(0,deepcopy(table[0]))
                elif name == 'order':
                    rows.reverse()
                elif name == 'type':
                    rows[pair]['rank'] = True
                elif name == 'span':
                    rows[pair]['span'] = rows[0]['span']
                else:
                    head[name] = {'credits':'1','mask':'01','lifetime':'none'}.get(name,'other')
                try:
                    emit(*a[:3],table,a[4],head,rows)
                except Exception as e:
                    invalid.append([name,type(e).__name__])
                    save(WORK/'direct.json',invalid)
                else:
                    raise AssertionError(name)
        return emit(*a)

    generate = producer.produce

    def forged(*args):
        result = generate(*args)
        # Recompute the producer's binding after borrowing a forced choice.
        result['automatic'][0]['mask'] = '1'
        result['binding'] = digest([result['root'],result['automatic'],result['units']])
        return result

    with patch.object(producer,'produce',forged):
        bad, _ = observe('forged',program,base,raw)
        assert bad['pair_subset']['status']=='INVALID' and 'units' not in bad['pair_subset']
    with patch.object(producer,'_emit',malformed):
        valid = one(2,'recovery',32832,frontier=False)
    assert len(invalid)==17
    assert valid['ordered']['S_order']['native'] == bad['ordered']['S_order']['native']
    assert compile_one('off',program).kernel_source == raw
    save(WORK/'reentry.json',dict(direct=invalid, prior=bad['pair_subset'],
                                  recovered=valid['pair_subset']['binding'], ordinary_unchanged=True))


def boundaries():
    from tilelang.engine.rv_contracts import digest
    for key in ('empty','reserved','actual','singleton','chain','overlap','too_many'):
        f = make(1 if key=='singleton' else 6 if key=='too_many' else 2, key=='chain')
        cfg = options(32832,1,frontier=False)
        if key=='empty':
            cfg['descriptor_pool']['registers'] = []
        if key=='reserved':
            cfg['descriptor_pool']['reserved'] = [11]
        if key=='actual':
            cfg['subset_study'] = dict(version=producer.VERSION,domain='actual')
        if key=='chain':
            cfg.update(budget=320, placement_budget=320)
        if key=='overlap':
            cfg['reserved'] = [[0,64]]
        raw = compile_one('off',f).kernel_source
        product = compile_one(key,f,rv_taskgraph='explain',rv_mixed_preview=cfg)
        assert raw==product.kernel_source
        m = product.rv_analysis['mixed_preview']
        result = m['pair_subset']
        save(WORK/(key+'.json'), dict(preview=m['status'], diagnostics=m['diagnostics'],
             result=result, role=m.get('role_comparison',{}).get('status'),
             attempts=m.get('address_comparison',{}).get('study',{}).get('attempts'),
             charges=m.get('role_charges'),ordinary=digest(raw)))
        assert result['status'] in ('UNKNOWN','UNSUPPORTED','BOUNDED','INVALID'), key
        if key=='actual':
            assert result['status']=='UNKNOWN'


def run():
    if os.environ['RV_STUDY_SET']=='fault':
        return negatives()
    if os.environ['RV_STUDY_SET']=='limits':
        return boundaries()
    for case in {'pilot':[(2,'pair',32832)],
                 'matrix':[(2,'pair',32832),(2,'hole',24576),(3,'three',24640),(5,'five',24640)],
                 'auto':[(5,'five',24640,11,False)],
                 'holdout':[(4,'four',24640,17,False)]}[os.environ['RV_STUDY_SET']]:
        one(*case)


if __name__ == '__main__':
    with ExitStack() as stack:
        traps = [stack.enter_context(patch.object(obj, name, side_effect=AssertionError(name)))
                 for obj, name in ((rv_snapshot_scope,'plan'),(rv_scope_text,'describe'))]
        run()
        assert not any(t.call_count for t in traps)
