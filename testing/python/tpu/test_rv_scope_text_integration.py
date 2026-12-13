# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""New native description on the same sealed V2 nodes. CPU compiler-only."""
import os
from test_rv_prefix_integration import inputs, verified, reject
from test_rv_pruned_integration import settings
from test_rv_mixed_integration import WORK,save,digest,tvm,compile_one
from tilelang.engine import rv_scope_text_check as audit


def scope(actions,end,**kw):
    return dict(settings(actions,end,**kw),scope_text=audit.VERSION)


def study(label,f,c,cfg):
    m,r = verified(label,f,cfg,c)
    if 'native_scopes' not in m:
        assert m['snapshot']['status']!='CONDITIONAL'
        assert m['scope_text_check'].startswith('WITHHELD_')
        return m
    x = m['native_scopes']
    assert m['scope_text_check']=='MATCHED' and x['execution_allowed'] is False
    assert x['source'].startswith(audit.MIXED_GUARD) and 'rvt_parallel' not in x['source']
    assert x['source'].count('rvt_sync_i(')==1
    assert x['source'].count('__tilelang_shadow_wait(')==len(m['wait_prefix']['cuts'])
    assert x['source'].count('__tilelang_shadow_scope_')==len(m['snapshot']['controls'])
    (WORK/label/'scoped.c').write_bytes(x['source'].encode())
    print(label, len(x['actions']),m['snapshot']['after'],flush=True)
    return m


def direct(m):
    from copy import deepcopy
    from test_rv_mixed_integration import schedule, TARGET, admit_private_build
    x = m['native_scopes']
    key = m['execution_choice']['selected']
    s = m['address_comparison']['trials'][key]['shadow']
    mod = tvm.ir.load_json(s['schedule_after_address'])
    calls = schedule.source_calls(mod,s['allocated_facts'],m['program'])
    fn = tvm._ffi.get_global_func('target.describe.tilelang_rv_mixed_shadow_v3')
    results = {}
    for fault in ('drop','extra','repeat','nested','id','late','early','other','pool','swap',
                  'group','limit','cross','wrong_slot','covers','missing','call','valid'):
        e,h,a = deepcopy((s['native_descriptor'],x['header'],x['actions']))
        nodes = list(calls)
        if fault=='drop':
            a.pop()
        elif fault=='extra':
            a[0]['allow']='1'
        elif fault=='repeat':
            a[1]['kind']='open'
        elif fault=='nested':
            a += [dict(v,id=str(i+2)) for i,v in enumerate(a)]
            h.update(count='4',limit='4')
        elif fault=='id':
            a[0]['id']='00'
        elif fault=='late':
            a[0]['right']=str(int(a[0]['right'])+2)
        elif fault=='early':
            a[1]['left']=str(int(a[1]['left'])-2)
        elif fault=='other':
            a[1]['entity']='0'*64
        elif fault=='pool':
            h['pool']+='0'
        elif fault=='swap':
            a.reverse()
        elif fault=='group':
            a[0]['group']='0'
        elif fault=='limit':
            h['limit']='1'
        elif fault=='cross':
            a[1]['right']=str(int(a[1]['right'])+1)
        elif fault=='wrong_slot':
            h['route']=h['route'][1:]
        elif fault=='covers':
            next(v for v in e if v['kind']=='wait')['covers']=''
        elif fault=='missing':
            del a[0]['left']
        elif fault=='call':
            nodes[0]=nodes[1]
        try:
            out = fn(mod,tvm.target.Target(TARGET),*(tvm.runtime.convert(v) for v in (e,nodes,h,a)))
        except Exception as exc:
            results[fault]=dict(error=str(exc))
            assert fault!='valid' and 'invalid RV shadow input' in str(exc),(fault,exc)
        else:
            assert fault=='valid' and str(out['source'])==x['source']
            results[fault]=dict(matched=True)
        save(WORK/'native_checks.json',results)

    class Pretend:
        def as_dict(self):
            return dict(x,kind='RV_SCOPED_TEXT',execution_allowed=True)
    try:
        admit_private_build(Pretend(),{},inputs_digest='',toolchain_sha256='0'*64,
                            purpose='model_library',inspection_args=())
    except PermissionError:
        pass
    else:
        raise AssertionError('private permit')


def faults():
    from unittest.mock import patch
    from tilelang.engine import rv_scope_text
    f,c = inputs(2)
    cfg = scope(2,32832)
    original = study('before',f,c,cfg)
    direct(original)
    make = rv_scope_text.describe

    def forge(*args):
        out = make(*args)
        # Change the C and observations together and sign those bytes again.
        row = next(v for v in out['events'] if v['kind']=='shadow_scope')
        row['action']='close'
        out['actions'][0]['kind']='close'
        out['source']=out['source'].replace('shadow_scope_open(', 'shadow_scope_close(',1)
        out['binding']=digest([out['header']['entity'],out['source'],out['events']])
        save(WORK/'tampered.json',out)
        return out

    with patch.object(rv_scope_text,'describe',forge):
        reject('coordinated',f,cfg,c,'native scope verification')
    assert compile_one('ordinary_after_fault',f).kernel_source==c
    assert study('recover',f,c,cfg)['native_scopes']['source']==original['native_scopes']['source']


def run():
    reserved = scope(2,32832)
    reserved['reserved']=[[32768,32832]]
    unknown = scope(2,32832)
    unknown['snapshot_study']['conditions']['residue_unobservable']=None
    suites = {
        'pair': [(2,'pair',scope(2,32832)),(2,'chain',scope(4,32832,budget=320))],
        'five': [(5,'zero',scope(0,24640)), (5,'half',scope(4,24640)), (5,'all',scope(8,24640))],
        'extra': [(4,'heldout',scope(4,24640)),(3,'third',scope(4,24640)),(6,'six',scope(10,24640))],
        'limits': [(2,'minus',scope(2,32831)),(2,'one_try',scope(2,32832,tries=1)),
                   (2,'one_replay',scope(2,32832,replays=1)),(2,'reserved',reserved),
                   (2,'no_end',scope(2,None)),(2,'small_end',scope(2,16575))],
        'conditions': [(2,'history',scope(2,32832,mode='history')),(2,'unknown',scope(2,32832,mode='unknown')),
                       (2,'residue',unknown),(2,'limit',scope(2,32832,plans=1)),
                       (2,'alternate',scope(2,32832,tr=17)),(2,'unchanged',scope(2,32832,policy='dependency'))],
        'outside': [(2,'no_pool',scope(2,32832,tr=None)), (2,'no_pool_over',scope(2,1,tr=None)),
                    (2,'one_credit',scope(2,32832,credits=1,split=False))],
    }
    suite = os.environ['RV_STUDY_SET']
    if suite=='faults':
        return faults()
    products, fixed = {}, []
    for n,label,cfg in suites[suite]:
        key = n,label=='chain'
        if key not in products:
            products[key]=inputs(*key)
        f,c=products[key]
        if label in ('small_end','no_pool_over'):
            reject(label,f,cfg,c,'reference outside')
            continue
        if suite=='outside':
            reject(label,f,cfg,c,'requires checked V2')
            continue
        m=study(label,f,c,cfg)
        if label in ('history','unknown','residue','limit'):
            assert 'native_scopes' not in m
            continue
        assert m['scope_text_check']=='MATCHED'
        if suite=='five':
            fixed.append(m)
        if label=='chain':
            fields = m['address_comparison']['study']['domain']
            assert fields['original']>4096 and fields['retained']<=4096
            assert m['execution_choice']['selected']!='baseline'
    if fixed:
        assert len({m['execution_export']['protected_text'] for m in fixed})==1
        assert len({m['native_scopes']['source'] for m in fixed})==3
        assert [len(m['snapshot']['after']) for m in fixed]==[4,2,0]


if __name__=='__main__':
    run()
