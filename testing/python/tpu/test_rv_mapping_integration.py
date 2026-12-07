# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Actual RV IR/C mapping diagnostics under rv_offline's CPU-only guard."""
from rv_offline import setup
T, tvm, lower, WORK, IDENTITY = setup()
from copy import deepcopy
import hashlib
import json
import os
import resource
from tilelang.engine import rv_backend_mapping as B
from tilelang.engine.rv_c_observation import inspect_c
from tilelang.engine.rv_evidence import raw_sha
from tilelang.engine.rv_mapping_verify import check_mapping
from tilelang.engine.rv_plan_verify import verify_plan
from rv_mapping_c_checks import check_actual_C_negatives

TARGET = 'tpu -mcpu=bm1690e -tpu-programming-model=rv'


def make(kind, n):
    @T.prim_func
    def example(A:T.Tensor((4,32*n),'float16'), B:T.Tensor((4,32*n),'float16'), C:T.Tensor((4,32*n),'float16')):
        with T.Kernel(1,is_cpu=True):
            x=T.alloc_shared((4,32),'float16')
            y=T.alloc_shared((4,32),'float16')
            z=T.alloc_shared((4,32),'float16')
            for i in T.serial(n):
                T.ppl_copy(A[0,i*32],x)
                if kind!='copy':
                    T.ppl_copy(B[0,i*32],y)
                    T.ppl_add(z,x,y)
                    if kind=='chain':
                        T.ppl_add(x,z,y)
                        T.ppl_copy(x,C[0,i*32])
                    else:
                        T.ppl_copy(z,C[0,i*32])
                else:
                    T.ppl_copy(x,C[0,i*32])
    return example


def compile_(f, **options):
    # cmodel is a target configuration string only. setup() rejects SDK dynamic
    # libraries, device nodes and subprocess execution before importing TVM.
    if options.get('rv_mapping_preview')=='describe':
        options['rv_mapping_source_identity']={k:deepcopy(IDENTITY[k]) for k in
            ('compiler_library','compiler_sha256','tvm_library','tvm_sha256','python_sources')}
    return lower(f, target=TARGET, runtime_only=True, runtime_mode='cmodel', **options)


results=[]
for kind,n in [('copy',1),('add',1),('chain',2),('add',5)]:
    case=f'{kind}_n{n}'; folder=WORK/case; folder.mkdir()
    f=make(kind,n)
    modes={'off':{}, 'explain':{'rv_taskgraph':'explain'},
           'bounded':{'rv_taskgraph':'explain','rv_plan_preview':'bounded'},
           'async_bounded':{'rv_taskgraph':'explain','rv_plan_preview':'async_bounded'},
           'mapping':{'rv_taskgraph':'explain','rv_mapping_preview':'describe'}}
    artifacts={name:compile_(f,**options) for name,options in modes.items()}
    source=artifacts['off'].kernel_source
    for name,artifact in artifacts.items():
        (folder/(name+'.c')).write_text(artifact.kernel_source)
        assert artifact.kernel_source==source, 'byte comparison failed: '+name
    assert artifacts['off'].rv_analysis is None
    g=artifacts['mapping'].rv_analysis
    (folder/'input.tir').write_text(f.script())
    for stage,ir in g['stages'].items(): (folder/(stage+'.tir')).write_text(ir)
    (folder/'analysis.json').write_text(json.dumps(g,indent=2)+'\n')
    preview=g['mapping_preview']
    assert preview['status']=='MAPPING_DIAGNOSTIC', preview
    check=preview['check']
    assert check['status']=='UNKNOWN' and not check['violations'], check
    assert check['structural_status']=='MATCHED_SUPPORTED_C_STRUCTURE', check
    assert not check['execution_allowed'] and check['backend_lowering']=='NOT_IMPLEMENTED'
    actual=check['actual_C_observation']
    assert len(actual['instances'])==len(g['tasks'])
    assert actual['issue_order']==[t['name'] for t in g['tasks']]
    assert all(x['operands'] for x in actual['instances'].values())
    assert any(x['rule']=='real_semantic_provider_not_admitted' for x in check['obligations'])
    (folder/'mapping.json').write_text(json.dumps(preview,indent=2)+'\n')
    # Coverage is a set, not an execution sequence: changing its presentation
    # order with a fresh validation must not invent a structural violation.
    reordered=deepcopy(g['plan']);reordered['events'][-1]['covers'].reverse()
    args=[g['lifecycle'],reordered,g['capability_contract'],g['verification_context']]
    v=verify_plan(*args)
    args += [v,preview['evidence'],preview['rules']]
    description=B.describe_mapping(*args,code=preview['code_observation'])
    order_check=check_mapping(*args,description,code=preview['code_observation']).as_dict()
    assert order_check['status']=='UNKNOWN' and not order_check['violations'], order_check
    (folder/'coverage_order_regression.json').write_text(json.dumps(order_check,indent=2)+'\n')
    # Change the real C and its claimed identity together: argument/fragment
    # checking must catch the difference independently of the artifact hash.
    mutations=[('wrong_register',source.replace('rvt_dma_ld(9, 32)','rvt_dma_ld(8, 32)',1))]
    if n>1:
        mutations.append(('loop_count',source.replace(f'i < {n};',f'i < {n+1};',1)))
    bad_results=[]
    for label,changed in mutations:
        assert changed!=source, 'mutation did not affect actual emitted C'
        p=deepcopy(g['lifecycle']); p['scope']['code_id']='generated-C-sha256:'+raw_sha(changed)
        checked=inspect_c(p,{'source':changed,'events':g['emission_events'],'format':'rv-copy-add-C-v1'})
        assert checked['structure']=='MISMATCH', checked
        bad_results.append({'mutation':label,'result':checked})
    (folder/'C_counterexamples.json').write_text(json.dumps(bad_results,indent=2)+'\n')
    strict=check_actual_C_negatives(g['lifecycle'],source,g['emission_events'],inspect_c,raw_sha)
    assert all(r['result']['structure']!='MATCHED_SUPPORTED_C_STRUCTURE' for r in strict), strict
    (folder/'C_format_negatives.json').write_text(json.dumps(strict,indent=2)+'\n')
    results.append({'case':case,'tasks':len(g['tasks']),'C_identical_modes':list(modes),
        'C_sha256':raw_sha(source),'structure':check['structural_status'],'semantics':check['status'],
        'execution_allowed':False,'actual_C_counterexamples':len(bad_results),'strict_C_negatives':len(strict)})

# Failure and unsupported format affect diagnostics only, never codegen.
f=make('add',1); off=compile_(f)
saved=B.describe_mapping
def fail(*args,**kw): raise RuntimeError('injected mapping failure')
B.describe_mapping=fail
try:
    failed=compile_(f,rv_taskgraph='explain',rv_mapping_preview='describe')
    assert failed.kernel_source==off.kernel_source
    assert failed.rv_analysis['mapping_preview']['status']=='mapping_analysis_failed'
finally: B.describe_mapping=saved
last=artifacts['mapping'].rv_analysis
unsupported=B.preview_safely(last,source.replace('for (int32_t','for (int64_t'))
assert unsupported['check']['status']!='VALID_UNDER_CONTRACT'
for options in ({'rv_mapping_preview':'apply'}, {'rv_mapping_preview':'describe'}):
    try:compile_(f,**options)
    except ValueError:pass
    else:raise AssertionError('application/default escape accepted')
IDENTITY['namespaces']={k:os.readlink('/proc/self/ns/'+k) for k in ('mnt','pid','net','ipc','user')}
IDENTITY['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
IDENTITY['loaded_shared_objects']=sorted({line.split()[-1] for line in open('/proc/self/maps') if '.so' in line and '/' in line})
assert not any(any(x in path.lower() for x in ('libtpuv7','emulator','libtorch','libcuda')) for path in IDENTITY['loaded_shared_objects'])
(WORK/'identity.json').write_text(json.dumps(IDENTITY,indent=2)+'\n')
(WORK/'results.json').write_text(json.dumps({'cases':results,'failure_preserves_C':True,
    'device_execution':0,'cmodel_execution':0},indent=2)+'\n')
print(json.dumps(results))
