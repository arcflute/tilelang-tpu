# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Real IR -> native allocator -> observed codegen integration (no execution)."""
from rv_offline import setup
T,tvm,lower,WORK,IDENTITY=setup()
import json
import hashlib
from tilelang.engine.tpu_rv_effects import explain_safely
from tilelang.engine.rv_plan_verify import verify_plan
from tilelang.engine.rv_plan_proposals import propose_plans, synthetic_projection
from tilelang.engine.rv_resources import original_capacity
from tilelang.engine.rv_async_proposals import propose_async_plans, async_synthetic_projection
from tilelang.engine.rv_contracts import digest
from copy import deepcopy

TARGET='tpu -mcpu=bm1690e -tpu-programming-model=rv'

def make(kind,n):
    @T.prim_func
    def example(A:T.Tensor((4,32*n),'float16'),B:T.Tensor((4,32*n),'float16'),C:T.Tensor((4,32*n),'float16')):
        with T.Kernel(1,is_cpu=True):
            x=T.alloc_shared((4,32),'float16')
            y=T.alloc_shared((4,32),'float16')
            z=T.alloc_shared((4,32),'float16')
            for i in T.serial(n):
                T.ppl_copy(A[0,i*32],x)
                if kind!='copy':
                    T.ppl_copy(B[0,i*32],y)
                    if kind=="mul":
                        T.ppl_mul(z,x,y)
                    else:
                        T.ppl_add(z,x,y)
                    if kind=='chain':
                        T.ppl_add(x,z,y)
                        T.ppl_copy(x,C[0,i*32])
                    else:
                        T.ppl_copy(z,C[0,i*32])
                else:
                    T.ppl_copy(x,C[0,i*32])
    return example

results=[]
for kind,n in [('copy',1),('add',1),('chain',2),('add',5)]:
    case=f'{kind}_n{n}';folder=WORK/case;folder.mkdir(exist_ok=True)
    f=make(kind,n)
    off=lower(f,target=TARGET,runtime_only=True,runtime_mode='cmodel')
    on=lower(f,target=TARGET,runtime_only=True,runtime_mode='cmodel',rv_taskgraph='explain')
    preview=lower(f,target=TARGET,runtime_only=True,runtime_mode='cmodel',rv_taskgraph='explain',rv_plan_preview='bounded')
    async_preview=lower(f,target=TARGET,runtime_only=True,runtime_mode='cmodel',rv_taskgraph='explain',rv_plan_preview='async_bounded')
    assert async_preview.kernel_source==off.kernel_source, 'async preview altered C'
    assert async_preview.rv_analysis['plan_preview']['candidates'][0]['verification']['status']=='UNKNOWN'
    assert len(async_preview.rv_analysis['plan_preview']['candidates'])==1
    (folder/'async_preview.c').write_text(async_preview.kernel_source)
    (folder/'real_async_preview.json').write_text(json.dumps(async_preview.rv_analysis['plan_preview'],indent=2)+'\n')
    assert preview.kernel_source==off.kernel_source, 'preview altered C'
    assert preview.rv_analysis['plan_preview']['candidates'][0]['verification']['status']=='UNKNOWN'
    assert preview.rv_analysis['plan_preview']['stopped'], 'real missing budget must not become synthetic assumptions'
    (folder/'preview.c').write_text(preview.kernel_source)
    (folder/'real_preview.json').write_text(json.dumps(preview.rv_analysis['plan_preview'],indent=2)+'\n')
    assert off.rv_analysis is None
    assert off.kernel_source==on.kernel_source, 'explain altered C; no normalization allowed'
    g=on.rv_analysis
    (folder/'input.tir').write_text(f.script())
    (folder/'off.c').write_text(off.kernel_source);(folder/'explain.c').write_text(on.kernel_source)
    (folder/'taskgraph.json').write_text(json.dumps(g,indent=2)+'\n')
    assert g['status']=='partial_explanation', g
    for stage,ir in g['stages'].items(): (folder/(stage+'.tir')).write_text(ir)
    assert any(e['domain']=='configuration' for e in g['edges'])
    assert any(e['kind']=='RAW' and e['domain']=='logical' for e in g['edges'])
    assert all('tpu_bdc_' not in c for c in (off.kernel_source,on.kernel_source))
    if kind=='chain':
        byid={t['name']:t for t in g['tasks']}
        assert any(e['kind']=='RAW' and e['domain']=='logical' and
                   byid[e['source']]['operation']==byid[e['destination']]['operation']=='tl.tpu.add' for e in g['edges'])
    if n==5:
        assert any(any(d[1]==4 for d in e['distance']) for e in g['edges']), 'cross-iteration distances lost'
    assert any(a['native'] and a['native']['lanes']==64 for t in g['tasks'] for a in t['accesses'])
    assert not any(e['status']=='satisfied_by_original_completion' for e in g['edges']), 'unknown SDK completion promoted'
    verdict = g['plan_validation']
    assert verdict['status'] == 'UNKNOWN', (case, verdict)
    assert verdict['original_order_preserved'] and not verdict['hardware_execution_evidence']
    assert g['lifecycle']['objects'] and any(o['lexical_scope'] not in (None, 'external', 'UNKNOWN')
                                           for o in g['lifecycle']['objects'].values())
    assert any(o['native'] and 'allocation_iterations' in o['native'] for o in g['lifecycle']['objects'].values())
    for key in ('lifecycle', 'plan', 'capability_contract', 'plan_validation'):
        (folder/(key+'.json')).write_text(json.dumps(g[key],indent=2)+'\n')
    def check_plan(plan):
        return verify_plan(g['lifecycle'], plan, g['capability_contract'], g['verification_context']).as_dict()
    # A deliberate RAW violation must beat the real target's unknown contracts.
    q = deepcopy(g['plan'])
    first = next(e for e in q['dependencies'] if e['kind'] == 'RAW' and e['certainty'] == 'exact')
    names = [e['task'] for e in q['events'] if e['kind'] == 'issue']
    i,j = names.index(first['source']), names.index(first['destination'])
    names[i],names[j] = names[j],names[i]
    q['events'] = [e for n in names for e in q['events'] if e.get('task') == n] + [e for e in q['events'] if e['kind']=='wait']
    bad = check_plan(q)
    assert bad['status'] == 'INVALID' and any(e['rule']=='original_semantic_order_violated' for e in bad['violations'])
    (folder/'rejected_raw_plan.json').write_text(json.dumps({'plan':q,'result':bad},indent=2)+'\n')
    if kind != 'copy':
        # The first two loads have independent logical storage, but share actual
        # emitted configuration registers. No real capture proof: UNKNOWN.
        q = deepcopy(g['plan']); names = [e['task'] for e in q['events'] if e['kind']=='issue']
        names[0],names[1] = names[1],names[0]
        q['events'] = [e for n in names for e in q['events'] if e.get('task')==n] + [e for e in q['events'] if e['kind']=='wait']
        limited = check_plan(q)
        assert limited['status']=='UNKNOWN', limited
        assert any(e['rule']=='configuration_overwritten_in_flight' for e in limited['obligations'])
        (folder/'independent_load_reorder_unknown.json').write_text(json.dumps({'plan':q,'result':limited},indent=2)+'\n')
    # Explicit model projection: separately indexed, never attached as real capability.
    original_hash=digest(g['lifecycle'])
    comparisons=[]
    for budget in (192,384):
        projected,contract,context=synthetic_projection(g['lifecycle'],capacity=original_capacity(g['lifecycle'])[0],budget=budget)
        plans=propose_plans(projected,contract,context,max_steps=512)
        assert all(c['verification']['status']=='VALID_UNDER_CONTRACT' for c in plans['candidates']), plans
        assert len(plans['candidates'])==3, plans['stopped']
        record={'domain':'synthetic_test','source_program_digest':original_hash,'projected_program':projected,
                'contract':contract,'context':context,'preview':plans}
        (folder/('synthetic_budget_'+str(budget)+'.json')).write_text(json.dumps(record,indent=2)+'\n')
        comparisons.append({'budget_per_lane':budget,'strategies':[
            {'strategy':c['strategy'],'order':[e['task'] for e in c['plan']['events'] if e['kind']=='issue'],
             'metrics':c['verification']['structural_metrics'],'status':c['verification']['status']} for c in plans['candidates']]})
    async_comparisons=[]
    for budget,capture,coverage in ((192,False,'all_prior_tasks'),(384,False,'all_prior_tasks'),
                                     (384,True,'all_prior_tasks'),(384,True,'explicit_prior_tasks')):
        projected,contract,context=async_synthetic_projection(g['lifecycle'],
            capacity=original_capacity(g['lifecycle'])[0],budget=budget,outstanding=2,
            wait_coverage=coverage,capture_at_issue=capture)
        plans=propose_async_plans(projected,contract,context)
        assert len(plans['candidates'])==3, plans['stopped']
        assert all(c['verification']['status']=='VALID_UNDER_CONTRACT' for c in plans['candidates']), plans
        assert all(t['states']==o['states'] for t,o in zip(projected['tasks'],g['lifecycle']['tasks'])), 'shared configuration silently privatized'
        record={'domain':'synthetic_test','source_program_digest':original_hash,'projected_program':projected,
                'contract':contract,'context':context,'preview':plans}
        if capture and kind!='copy':
            opposite=deepcopy(contract);opposite['facts']['configuration_capture_at_issue']['value']=False
            result=verify_plan(projected,plans['candidates'][1]['plan'],opposite,context).as_dict()
            assert result['status']=='INVALID' and any(x['rule']=='configuration_overwritten_in_flight' for x in result['violations'])
            record['same_plan_without_capture_assumption']=result
        label=f'async_budget_{budget}_capture_{capture}_{coverage}'
        (folder/(label+'.json')).write_text(json.dumps(record,indent=2)+'\n')
        async_comparisons.append({'budget':budget,'capture_at_issue':capture,'coverage':coverage,'outstanding':2,
            'strategies':[{'strategy':c['strategy'],'order':[e['task'] for e in c['plan']['events'] if e['kind']=='issue'],
                'waits':[e for e in c['plan']['events'] if e['kind']=='wait'],
                'metrics':c['verification']['structural_metrics'],'status':c['verification']['status'],
                'numerical_dependencies_retained':c['plan']['dependencies']==g['plan']['dependencies']}
                for c in plans['candidates']]})
    (folder/'async_comparisons.json').write_text(json.dumps(async_comparisons,indent=2)+'\n')
    assert digest(g['lifecycle'])==original_hash, 'projection modified real program'
    (folder/'plan_comparisons.json').write_text(json.dumps(comparisons,indent=2)+'\n')
    results.append({'case':case,'tasks':len(g['tasks']),'edges':len(g['edges']),
                    'off_explain_C_identical':True,'preview_C_identical':True,'async_preview_C_identical':True,'async_projection_combinations':4,'synthetic_comparison_budgets':[192,384],'original_plan_status':verdict['status'],
                    'obligations':len(verdict['obligations']),'RAW_counterexample':'INVALID','source_sha256':hashlib.sha256(on.kernel_source.encode()).hexdigest()})
# A real, code-generatable operation outside the M1 whitelist stays unknown.
f=make('mul',1)
unknown=lower(f,target=TARGET,runtime_only=True,runtime_mode='cmodel',rv_taskgraph='explain')
plain=lower(f,target=TARGET,runtime_only=True,runtime_mode='cmodel')
assert unknown.kernel_source==plain.kernel_source
assert any('unsupported_operation_or_implicit_scratch' in t['unknown'] for t in unknown.rv_analysis['tasks'])
assert any(e['kind']=='UNKNOWN' for e in unknown.rv_analysis['edges'])
assert any(e['kind']=='lifecycle' and e['position']=='after_function' and e['operation']=='rvt_sync_i' for e in unknown.rv_analysis['emission_events'])
(WORK/'unsupported_mul.json').write_text(json.dumps(unknown.rv_analysis,indent=2)+'\n')
# A failed analysis sidecar does not modify default codegen, nor assert no edges.
mod=tvm.IRModule({'example':make('add',1)})
failed=explain_safely(mod,mod,[])
assert failed['status']=='analysis_failed' and not failed['reordering_enabled']
import tilelang.engine.tpu_rv_effects as effects
original=effects.explain
def fail(*_):raise RuntimeError('injected analysis failure')
effects.explain=fail
f=make('add',1)
a=lower(f,target=TARGET,runtime_only=True,runtime_mode='cmodel',rv_taskgraph='explain')
b=lower(f,target=TARGET,runtime_only=True,runtime_mode='cmodel')
assert a.rv_analysis['status']=='analysis_failed' and a.kernel_source==b.kernel_source
effects.explain=original
import tilelang.engine.rv_plan_proposals as proposals
saved_propose=proposals.propose_plans
def fail_preview(*_,**__):raise RuntimeError('injected preview failure')
proposals.propose_plans=fail_preview
preview_failed=lower(f,target=TARGET,runtime_only=True,runtime_mode='cmodel',rv_taskgraph='explain',rv_plan_preview='bounded')
assert preview_failed.kernel_source==b.kernel_source and preview_failed.rv_analysis['plan_preview']['status']=='proposal_failed'
proposals.propose_plans=saved_propose
preview_budget=lower(f,target=TARGET,runtime_only=True,runtime_mode='cmodel',rv_taskgraph='explain',rv_plan_preview='bounded',rv_plan_preview_limits={'max_candidates':0})
assert preview_budget.kernel_source==b.kernel_source and preview_budget.rv_analysis['plan_preview']['status']=='INVALID_ANALYSIS_BUDGET'
bad_limit_type=lower(f,target=TARGET,runtime_only=True,runtime_mode='cmodel',rv_taskgraph='explain',rv_plan_preview='bounded',rv_plan_preview_limits=['invalid'])
assert bad_limit_type.kernel_source==b.kernel_source and bad_limit_type.rv_analysis['plan_preview']['status']=='INVALID_ANALYSIS_BUDGET'
import tilelang.engine.rv_async_proposals as async_proposals
saved_async=async_proposals.propose_async_plans
async_proposals.propose_async_plans=fail_preview
async_failed=lower(f,target=TARGET,runtime_only=True,runtime_mode='cmodel',rv_taskgraph='explain',rv_plan_preview='async_bounded')
assert async_failed.kernel_source==b.kernel_source and async_failed.rv_analysis['plan_preview']['status']=='proposal_failed'
async_proposals.propose_async_plans=saved_async
for limits in ({'max_steps':0}, {'max_candidates':1}, ['invalid']):
    guarded=lower(f,target=TARGET,runtime_only=True,runtime_mode='cmodel',rv_taskgraph='explain',rv_plan_preview='async_bounded',rv_plan_preview_limits=limits)
    assert guarded.kernel_source==b.kernel_source
    assert guarded.rv_analysis['plan_preview']['status'] in ('INVALID_ANALYSIS_BUDGET','BOUNDED_OR_BLOCKED')
# Synthetic adapter negatives complement (and do not count as) real codegen cases.
def region_fixture(offset=0, strides=None, dynamic=False):
    src=tvm.tir.decl_buffer((4,32), 'float16', name='view', elem_offset=offset, strides=strides)
    dst=tvm.tir.decl_buffer((4,32), 'float16', name='out')
    index=tvm.tir.Var('dynamic_index', 'int32') if dynamic else tvm.tir.IntImm('int32',0)
    def region(buf,mode,first):
        return tvm.tir.call_intrin('handle',tvm.ir.Op.get('tl.region'),tvm.tir.BufferLoad(buf,[first,0]),mode,4,32)
    call=tvm.tir.call_extern('handle','tl.tpu.copy',region(src,1,index),region(dst,2,0))
    func=tvm.tir.PrimFunc([src.data,dst.data],tvm.tir.Evaluate(call),buffer_map={src.data:src,dst.data:dst}).with_attr('global_symbol','fixture')
    mod=tvm.IRModule({'fixture':func})
    # Empty emission intentionally leaves configuration unknown in this fixture.
    event={'kind':'operation','task_id':'fixture/t0','operation':'tl.tpu.copy','emitted_c':''}
    graph=explain_safely(mod,mod,[event])
    assert graph['status']=='partial_explanation',graph
    assert graph['tasks'][0]['accesses'][0]['region'] is None
    assert 'dynamic_or_unknown_region' in graph['tasks'][0]['unknown']
for kwargs in ({'offset':1},{'strides':[64,1]},{'dynamic':True}):
    region_fixture(**kwargs)
for target, mode in [(TARGET, 'schedule'), ('tpu -mcpu=bm1690e -tpu-programming-model=tpukernel', 'explain')]:
    try:
        lower(f,target=target,runtime_only=True,runtime_mode='cmodel',rv_taskgraph=mode)
    except ValueError:
        pass
    else:
        raise AssertionError('unsupported analysis mode/target was accepted')
import os
import resource
IDENTITY['namespaces']={k:os.readlink('/proc/self/ns/'+k) for k in ('mnt','pid','net','ipc','user')}
IDENTITY['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
IDENTITY['loaded_shared_objects']=sorted({line.split()[-1] for line in open('/proc/self/maps') if '.so' in line and '/' in line})
assert not any(any(x in path.lower() for x in ('libtpuv7','emulator','libtorch','libcuda')) for path in IDENTITY['loaded_shared_objects'])
(WORK/'identity.json').write_text(json.dumps(IDENTITY,indent=2)+'\n')
(WORK/'results.json').write_text(json.dumps({'cases':results,'analysis_failure_preserves_C':True,'real_unsupported_mul_conservative':True,'synthetic_adapter_region_negatives':3,'device_execution':0,'cmodel_execution':0},indent=2)+'\n')
print(json.dumps(results))
