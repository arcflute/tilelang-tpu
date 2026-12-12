# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Real IR experiment. Use rv_offline only. No SDK or runtime execution."""
import json
import os
from copy import deepcopy
from unittest.mock import patch

from rv_offline import setup

T, tvm, lower, WORK, identity = setup()
from tilelang.engine import rv_mixed_preview as preview
from tilelang.engine import rv_shadow_schedule as schedule
from tilelang.engine import rv_shadow_schedule_check as check
from tilelang.engine.rv_contracts import digest
from tilelang.engine.rv_mixed_check import check_result
from tilelang.engine.rv_model_binding import admit_private_build

TARGET = 'tpu -mcpu=bm1690e -tpu-programming-model=rv'


def make(n, chain=False):
    @T.prim_func
    def example(A:T.Tensor((4,32*n),'float16'), B:T.Tensor((4,32*n),'float16'),
                C:T.Tensor((4,32*n),'float16')):
        with T.Kernel(1,is_cpu=True):
            x=T.alloc_shared((4,32),'float16')
            y=T.alloc_shared((4,32),'float16')
            z=T.alloc_shared((4,32),'float16')
            for i in T.serial(n):
                T.ppl_copy(A[0,i*32],x)
                T.ppl_copy(B[0,i*32],y)
                T.ppl_add(z,x,y)
                if chain:
                    T.ppl_add(x,z,y)
                    T.ppl_copy(x,C[0,i*32])
                else:
                    T.ppl_copy(z,C[0,i*32])
    return example.with_attr('tir.noalias', True)


def options(scenario='P1', budget=256, credits=2, **kw):
    return dict(scenario=scenario, budget=budget, credits=credits, reserved=[], **kw)


def save(path, data):
    path.write_text(json.dumps(data, separators=(',',':'))+'\n')


calls, cases = [], []
loaded = {k:identity[k] for k in ('compiler_library','compiler_sha256','tvm_library','tvm_sha256')}


def compile_one(label, f, **kw):
    calls.append([label, list(kw)])
    save(WORK/'CALLS.json', calls)
    before = tvm.ir.save_json(f)
    cfg = dict(tvm.transform.PassContext.current().config)
    saved = deepcopy(kw)
    product = lower(f, target=TARGET, runtime_only=True, runtime_mode='cmodel',
                    rv_mapping_source_identity=loaded, **kw)
    assert tvm.ir.structural_equal(f, tvm.ir.load_json(before), map_free_vars=True)
    assert cfg == dict(tvm.transform.PassContext.current().config) and saved == kw
    save(WORK/'IDENTITY.json', identity)
    assert not identity['blocked_actions']
    return product


def outcome(label, f, opts, ordinary):
    print('start', label, flush=True)
    a = compile_one(label, f, rv_taskgraph='explain', rv_mixed_preview=opts)
    assert a.kernel_source == ordinary
    graph = a.rv_analysis
    m = graph['mixed_preview']
    folder = WORK/label
    folder.mkdir()
    save(folder/'analysis.json', graph)
    (folder/'R.c').write_text(ordinary)
    if m['status'] != 'MIXED_SHADOW_OBSERVED':
        for attempt in [m.get('control', {})] + m['attempts']:
            sh = attempt.get('shadow', {})
            print(attempt.get('status'), attempt.get('check'), sh.get('diagnostics'),
                  sh.get('storage_reference',{}).get('diagnostics'),flush=True)
        raise AssertionError(m['diagnostics'])
    selected = next(row for row in [m['control']] + m['attempts'] if row['plan_digest'] == m['selected'])
    sh = selected['shadow']
    assert selected['status']=='OBSERVED' and selected['real_check']['status']=='UNKNOWN'
    assert m['real_plan_status']=='UNKNOWN' and sh['SDK_wait_binding']=='UNBOUND'
    assert sh['schedule_source'].startswith(check.MIXED_GUARD)
    assert sh['schedule_source'].count('rvt_sync_i(')==1
    assert sh['schedule_source'].count('rvt_fadd(')>0
    assert not any(sh[k] for k in ('production_schedule_applied','H','execution_allowed',
                                   'automatic_application_allowed','board_allowed'))
    (folder/'mixed.c').write_text(sh['schedule_source'])
    (folder/'control.c').write_text(m['control']['shadow']['schedule_source'])
    for key,text in graph['stages'].items():
        (folder/(key+'.tir')).write_text(text)
    for key in ('before','after'):
        (folder/('storage_'+key+'.tir')).write_text(sh['storage_reference']['shadow_'+key+'_text'])
        (folder/('schedule_'+key+'.tir')).write_text(sh['schedule_'+key+'_text'])
    measured = selected['measured']
    assert measured['active']<=opts['budget'] and measured['reserved']<=m['options']['placement_budget']
    assert measured['peak']<=opts['credits']
    label_row = dict(label=label, measured=measured, selected=m['selected'],
                     status=m['status'], attempts=[x['status'] for x in m['attempts']],
                     search=m['search'], count=len(m['candidates']), options=opts)
    cases.append(label_row)
    save(WORK/'CASES.json', cases)
    print(label, measured['order'], measured['active'], measured['reserved'], measured['highest_end'],
          label_row['attempts'], flush=True)
    return graph, selected


def run_matrix():
    # Same source, fixed budgets. Only the prediction policy changes on the
    # active-only test. Both modes still run the full native reservation gate.
    for kind,n,rows in [
            ('add',2,[('add2',options())]),
            ('chain',2,[('chain2',options(budget=320))]),
            ('add',1,[('add1',options())]),
            ('add',3,[('add3',options())]),
            ('add',5,[('add5',options()),('active5',options(predict=False)),
                      ('tight5',options(budget=192)),('serial5',options(credits=1)),
                      ('held5',options('P0')),('capture5',options('P2'))])]:
        f = make(n, kind=='chain')
        off = compile_one(kind+str(n)+':off',f)
        explain = compile_one(kind+str(n)+':explain',f,rv_taskgraph='explain')
        assert off.rv_analysis is None and 'mixed_preview' not in explain.rv_analysis
        assert off.kernel_source == explain.kernel_source
        for label,opts in rows:
            graph, selected = outcome(label,f,opts,off.kernel_source)
            m = graph['mixed_preview']
            if label in ('add2','add3','add5'):
                assert selected['measured']['cross'] > 0
            if label == 'active5':
                assert m['attempts'][0]['status']=='PLACEMENT_REFUSED'
                assert m['attempts'][0]['plan_digest']!=m['selected']
            if label in ('serial5','held5'):
                assert selected['measured']['peak']==1
            if label=='add5':
                assert m['search']['rejections']['predicted_reservation']>0
    print('PASS matrix',len(cases),len(calls))


if os.getenv('RV_MIXED_TEST_SET','matrix')=='matrix':
    run_matrix()


def negatives():
    from tvm import tir, ir
    from tilelang.engine.rv_evidence import raw_sha
    from tilelang.engine.rv_mixed_check import VALID
    from types import SimpleNamespace
    from tilelang.engine import rv_shadow_storage as storage

    f = make(2)
    ordinary = compile_one('risk:off', f).kernel_source
    graph, selected = outcome('negative_source', f, options(), ordinary)
    m = graph['mixed_preview']
    p,c,x = (m[k] for k in ('program','contract','context'))
    out = selected['shadow']
    q = out['rebound_plan']
    spec = dict(program=p, contract=c, context=x, placement={'budget':256},
                plan=next(r['plan'] for r in m['candidates'] if r['plan_digest']==m['selected']),
                requirements=selected['requirements'])
    snap = digest(spec)
    mod = tvm.ir.load_json(out['schedule_after_address'])
    ref = out['reference_facts']
    source = out['schedule_source']
    root = WORK/'mutations'
    root.mkdir()
    results = {}

    def record(name, result):
        results[name] = result
        save(WORK/'NEGATIVES.json', results)
        assert result['status'] == 'INVALID', (name,str(result)[:160])

    def mutate_c(name, edit):
        changed = edit(source)
        assert changed != source
        observed = deepcopy(out['schedule_analysis']['lifecycle'])
        observed['scope']['code_id']='generated-C-sha256:'+raw_sha(changed)
        events = deepcopy(out['schedule_analysis']['emission_events'])
        for e in events:
            if e['kind']=='operation':
                e['emitted_c']=edit(e['emitted_c'])
        code=dict(source=changed,events=events,format='rv-copy-add-C-v1')
        result=check.check_c(observed,code,out['allocated_facts']['source_tasks'],q,
                             out['storage_reference']['shadow_source'])
        save(root/(name+'.json'),{'program':observed,'code':code})
        record(name,{'status':result['status'],'violations':result['violations']})

    for name,old,new in [
            ('round','rvt_cfg_round_mode(0)','rvt_cfg_round_mode(1)'),
            ('saturation','rvt_cfg_satu(0, false)','rvt_cfg_satu(0, true)'),
            ('remove_cfg','rvt_cfg_round_mode(0);',''),
            ('extra_cfg','rvt_cfg_round_mode(0);','rvt_cfg_round_mode(0); rvt_cfg_round_mode(0);'),
            ('descriptor_order','rvt_cfg_satu(0, false);\n  rvt_cfg_round_mode(0);',
             'rvt_cfg_round_mode(0);\n  rvt_cfg_satu(0, false);'),
            ('add_swapped_inputs','rvt_fadd(10, 8, 9)','rvt_fadd(10, 9, 8)'),
            ('register','rvt_tr(10,','rvt_tr(7,'),
            ('layout','HW_ALIGN_LAYOUT','FREE_LAYOUT'),
            ('offset','+(32) * 1','+(0) * 1'),
            ('stride','{256, 64, 64, 1}','{256, 32, 32, 1}'),
            ('split','rvt_fadd(10, 8, 9);','\n  __tilelang_shadow_wait(7);\n  rvt_fadd(10, 8, 9);'),
            ('final', '  __tilelang_shadow_wait('+str(len(q['events'])-1)+');',''),
            ('body_sdk','__tilelang_shadow_wait(4)','rvt_sync_i(0, 0)'),
            ('guard',check.MIXED_GUARD,''),
            ('wrapper','rvt_sync_i(0xdeadbeef, 0)','rvt_sync_i(0, 0)')]:
        mutate_c(name,lambda s:s.replace(old,new))

    def delay_stride(text):
        lines=text.splitlines(True)
        idx=next((i for i,line in enumerate(lines) if 'tpu_aligned_stride(' in line),None)
        if idx is not None:
            line=lines.pop(idx)
            lines.insert(next(i for i,z in enumerate(lines) if 'rvt_dma_ld(' in z)+1,line)
        return ''.join(lines)
    mutate_c('late_stride',delay_stride)

    def native(label, module, desc, table, outlet='mixed_shadow_v1', allowed=False):
        fn=tvm._ffi.get_global_func('target.describe.tilelang_rv_'+outlet)
        extra=['rv-model-prefix-wait-v1'] if outlet=='conditional_model_wait' else []
        try:
            data=fn(module,tvm.target.Target(TARGET),tvm.runtime.convert(desc),
                    tvm.runtime.convert(table),*extra)
        except Exception as exc:
            if allowed:
                raise
            record(label,dict(status='INVALID',error=str(exc)))
        else:
            assert allowed, label
            assert str(data['source'])==source

    descriptor=out['native_descriptor']
    table=schedule.source_calls(mod,out['allocated_facts'],p)
    add_index=next(i for i,t in enumerate(p['tasks']) if t['operation']=='tl.tpu.add')
    def mutate_ir(label, edit, native_reject=True):
        gv,func=next(iter(mod.functions.items()))
        def change(call):
            if call.same_as(table[add_index]):
                return tir.Call(call.dtype,call.op,edit(list(call.args)),call.span)
        body=tir.stmt_functor.ir_transform(func.body,None,change,['tir.Call'])
        changed=ir.IRModule({gv:func.with_body(body)},attrs=mod.attrs)
        (root/(label+'.ir.json')).write_text(ir.save_json(changed))
        try:
            facts=check.read_schedule(changed,ref,p)
        except ValueError as exc:
            record(label,dict(status='INVALID',error=str(exc)))
        else:
            bound={**out['allocated_event_binding'],'IR_digest':facts['IR_digest']}
            got=check.check_relation(ref,facts,p,q,c,x,bound)
            save(root/(label+'.facts.json'),facts)
            record(label,dict(status=got['status'],violations=got['violations']))
        if native_reject:
            native('ffi_'+label,changed,descriptor,schedule.source_calls(changed,out['allocated_facts'],p))

    mutate_ir('missing_operand',lambda a:a[:-1])
    mutate_ir('extra_operand',lambda a:a+a[-1:])
    mutate_ir('mul',lambda a:[tir.StringImm('tl.tpu.mul')]+a[1:])
    mutate_ir('swap_lhs_rhs',lambda a:a[:2]+[a[3],a[2]],False)
    def tail(a):
        r=a[3]
        return a[:3]+[tir.Call(r.dtype,r.op,list(r.args[:-1])+[31])]
    mutate_ir('partial',tail)
    def other_iteration(a):
        load = table[next(i for i,t in enumerate(p['tasks'])
                          if i>add_index and t['accesses'][0]['space']=='GMEM')]
        r=a[2]
        return a[:2]+[tir.Call(r.dtype,r.op,[load.args[2].args[0]]+list(r.args[1:]))]+a[3:]
    mutate_ir('wrong_iteration',other_iteration,False)
    native('ffi_incomplete',mod,descriptor[:-1],table)
    native('ffi_wrong_source',mod,descriptor,list(reversed(table)))
    native('ffi_copy_gate',mod,descriptor,table,'shadow_schedule')
    native('ffi_conditional_gate',mod,descriptor,table,'conditional_model_wait')
    native('ffi_recovery',mod,descriptor,table,allowed=True)
    for key in ('execution_allowed','production_schedule_applied','board_allowed'):
        record(key,check_result(graph,spec,{**out,key:True},ordinary,loaded))
    bad=deepcopy(out)
    bad['actual_addresses'][1]=bad['actual_addresses'][0]
    record('same_address',check_result(graph,spec,bad,ordinary,loaded))
    for name,change in [('stale_signature',lambda a:a.update(source_inputs='old')),
                        ('float_zero',lambda a:a.update(H=0.0)),
                        ('stale_compiler',lambda a:a.update(source_identity={})),
                        ('storage_C',lambda a:a['storage_reference'].update(shadow_source=
                            a['storage_reference']['shadow_source'].replace('rvt_fadd(10, 8, 9)','rvt_fadd(10, 9, 8)')))]:
        bad=deepcopy(out)
        change(bad)
        record(name,check_result(graph,spec,bad,ordinary,loaded))
    fake=SimpleNamespace(as_dict=lambda:{**out,'execution_allowed':True})
    try:
        admit_private_build(fake,{},inputs_digest='0'*64,toolchain_sha256='0'*64,
                            purpose='model_library',inspection_args=())
    except PermissionError as exc:
        record('old_permit',dict(status='INVALID',error=str(exc)))
    else:
        raise AssertionError('private build permit escaped')

    for name,request in [('limited',options(attempts=1)),('budget',options(placement_budget=128)),
                         ('raise_budget',dict(options(),placement_budget=512)),
                         ('forged',dict(options(),execution_allowed=True))]:
        result=compile_one(name,f,rv_taskgraph='explain',rv_mixed_preview=request)
        got=result.rv_analysis['mixed_preview']
        assert result.kernel_source==ordinary and 'selected' not in got and got['diagnostics']
        save(WORK/(name+'.json'),got)
    # A failing consumer is terminal. Never reclassify as a placement miss.
    real=storage.preview_safely
    def fault(*args, **kw):
        if fault.count:
            raise RuntimeError('injected failure after control')
        fault.count+=1
        return real(*args,**kw)
    fault.count=0
    with patch.object(storage,'preview_safely',side_effect=fault):
        failed=compile_one('fault',f,rv_taskgraph='explain',rv_mixed_preview=options())
    got=failed.rv_analysis['mixed_preview']
    save(WORK/'fault.json',got)
    assert failed.kernel_source==ordinary and 'selected' not in got
    assert len(got['attempts'])==1 and got['attempts'][0]['status']=='CHECK_FAILED'
    assert 'injected failure' in str(got['attempts'][0]['shadow']['diagnostics'])
    assert digest(spec)==snap
    out['schedule_source']='modified by caller'
    recovered,again=outcome('recovery',f,options(),ordinary)
    assert again['shadow']['schedule_source']==source and digest(spec)==snap
    assert again['check']['status']==VALID
    print('PASS negative checks',len(results),'recovery',len(calls))


if os.getenv('RV_MIXED_TEST_SET')=='negative':
    negatives()


def boundaries():
    """Placement-only tightening, reserved space and the graph size limit."""
    f = make(2)
    ordinary = compile_one('placement:off', f).kernel_source
    base = options(predict=False)
    graph, _ = outcome('placement_open', f, base, ordinary)
    opened = graph['mixed_preview']
    lowered = compile_one('placement_tight', f, rv_taskgraph='explain',
                          rv_mixed_preview={**base, 'placement_budget':192})
    assert lowered.kernel_source == ordinary
    tight = lowered.rv_analysis['mixed_preview']
    save(WORK/'placement_tight.json', lowered.rv_analysis)
    assert tight['ranking'] == opened['ranking']
    assert tight['attempts'][0]['status'] == 'PLACEMENT_REFUSED'
    assert tight.get('selected') != opened['selected']
    assert all(a['status'] in ('PLACEMENT_REFUSED', 'OBSERVED') for a in tight['attempts'])
    if 'selected' not in tight:
        assert tight['diagnostics'] == ['ValueError: no checked placement in bounded pool']
    else:
        assert tight['attempts'][-1]['measured']['reserved'] <= 192
    # Exclude the second aligned region of the second bank, without programming
    # any particular final address. Greedy may be repaired by replay.
    native = opened['control']['shadow']['native_problem']
    bank = native['bank_size'] + native['alignment']
    cfg = dict(options(), reserved=[[bank,bank + native['alignment']]])
    excluded, _ = outcome('excluded', f, cfg, ordinary)
    assert excluded['mixed_preview']['control']['shadow']['allocation_limits']['reserved']==cfg['reserved']
    picked = excluded['mixed_preview']
    observed = next(a['shadow'] for a in picked['attempts'] if a['plan_digest']==picked['selected'])
    assert 'reserved_overlap' in observed['default_address_check']['violations']
    assert observed['address_check']['status']=='VALID_UNDER_CONTRACT'
    for n in (8,9):
        f = make(n)
        baseline = compile_one('limit:off', f).kernel_source
        row = compile_one('limit:'+str(n), f, rv_taskgraph='explain',
                          rv_mixed_preview=options(attempts=1))
        assert row.kernel_source == baseline
        (WORK/('add'+str(n)+'.c')).write_text(baseline)
        save(WORK/('limit'+str(n)+'.json'), row.rv_analysis)
        result = row.rv_analysis['mixed_preview']
        assert 'selected' not in result and result['diagnostics']
        if n == 8:
            assert len(result['program']['tasks'])==32 and result['search']['limited']
        else:
            # The real effect collector declines a loop past its expansion
            # bound before search, leaving no precise allocation/use selector.
            assert 'ambiguous allocation/use index' in str(result['diagnostics'])
            assert any('unexpanded loop' in d for d in row.rv_analysis['diagnostics'])
    print('PASS placement and bounds', len(calls))


if os.getenv('RV_MIXED_TEST_SET')=='boundary':
    boundaries()
