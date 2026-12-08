# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Real CPU IR/C lowering and independent actual-C negatives. No SDK execution."""
from rv_offline import setup
T, tvm, lower, WORK, IDENTITY = setup()
from copy import deepcopy
import json
import os
import resource
from tilelang.engine import rv_serial_lowering as S
from tilelang.engine.rv_lowering_check import check_candidate, check_is_current
from tilelang.engine.rv_contracts import digest
from tilelang.engine.rv_evidence import raw_sha
from tilelang.engine.rv_plan_verify import verify_plan
from tilelang.engine.rv_validation_boundary import kernel_context

TARGET = 'tpu -mcpu=bm1690e -tpu-programming-model=rv'


def make(kind='copy', n=1, width=32):
    @T.prim_func
    def example(A:T.Tensor((4,width*n),'float16'), B:T.Tensor((4,width*n),'float16'), C:T.Tensor((4,width*n),'float16')):
        with T.Kernel(1,is_cpu=True):
            x=T.alloc_shared((4,width),'float16')
            y=T.alloc_shared((4,width),'float16')
            z=T.alloc_shared((4,width),'float16')
            for i in T.serial(n):
                T.ppl_copy(A[0,i*width],x)
                if kind!='copy':
                    T.ppl_copy(B[0,i*width],y)
                    T.ppl_add(z,x,y)
                    if kind=='chain':
                        T.ppl_add(x,z,y)
                        T.ppl_copy(x,C[0,i*width])
                    else:
                        T.ppl_copy(z,C[0,i*width])
                else:
                    T.ppl_copy(x,C[0,i*width])
    return example


def compile_(f, **options):
    options['rv_mapping_source_identity']={k:deepcopy(IDENTITY[k]) for k in
        ('compiler_library','compiler_sha256','tvm_library','tvm_sha256')}
    return lower(f,target=TARGET,runtime_only=True,runtime_mode='cmodel',**options)


def save(folder, name, data):
    (folder/name).write_text(json.dumps(data,indent=2)+'\n')


results=[]
for kind,n in [('copy',1),('add',1),('chain',2),('add',5)]:
    folder=WORK/f'{kind}_n{n}';folder.mkdir()
    f=make(kind,n)
    modes={'off':{},'explain':{'rv_taskgraph':'explain'},
        'bounded':{'rv_taskgraph':'explain','rv_plan_preview':'bounded'},
        'async_bounded':{'rv_taskgraph':'explain','rv_plan_preview':'async_bounded'},
        'mapping':{'rv_taskgraph':'explain','rv_mapping_preview':'describe'},
        'draft':{'rv_taskgraph':'explain','rv_lowering_preview':'draft'}}
    artifacts={name:compile_(f,**opts) for name,opts in modes.items()}
    source=artifacts['off'].kernel_source
    for mode,a in artifacts.items():
        assert source==a.kernel_source, mode
        (folder/(mode+'.c')).write_text(a.kernel_source)
    # Legacy cases lack explicit noalias or are outside Copy N1. They fall back.
    g=artifacts['draft'].rv_analysis
    assert g['lowering_preview']['status']=='lowering_not_available',g['lowering_preview']
    (folder/'input.tir').write_text(f.script())
    for stage,ir in g['stages'].items(): (folder/(stage+'.tir')).write_text(ir)
    save(folder,'analysis.json',g)
    results.append({'case':folder.name,'C_sha256':raw_sha(source),'byte_identical_modes':list(modes),
                    'draft_status':g['lowering_preview']['status']})

# Two full tiles demonstrate use of actual parameters/native allocation, not
# a hard-coded text kernel. noalias is an explicit IR precondition, not a test
# claiming that real host arguments were checked.
positive=[]
for width in (32,64):
    folder=WORK/f'copy_full_{width}';folder.mkdir()
    f=make(width=width).with_attr('tir.noalias',True)
    normal=compile_(f)
    artifact=compile_(f,rv_taskgraph='explain',rv_lowering_preview='draft')
    assert artifact.kernel_source==normal.kernel_source
    g=artifact.rv_analysis;pr=g['lowering_preview']
    save(folder,'preview.json',pr);save(folder,'analysis.json',g)
    (folder/'input.tir').write_text(f.script())
    for stage,ir in g['stages'].items(): (folder/(stage+'.tir')).write_text(ir)
    (folder/'original.c').write_text(normal.kernel_source)
    assert pr['status']=='UNADMITTED_LOWERING_DRAFT',pr
    d=pr['candidate'];(folder/'candidate.unadmitted.c.txt').write_text(d['candidate_source'])
    assert pr['check']['structure']=='MATCHED_UNBOUND_WAIT_DRAFT',pr['check']
    assert pr['check']['status']=='UNKNOWN' and not pr['check']['violations']
    assert d['validation']['status']=='UNKNOWN' and not d['validation']['violations'], d['validation']
    assert not pr['check']['complete_compilable_C'] and not pr['check']['execution_allowed']
    assert d['host_handoff']['host_status']=='UNPROVEN'
    assert d['candidate_source']!=normal.kernel_source and d['candidate_source'].startswith(S.GUARD)
    assert len([e for e in pr['plan']['events'] if e['kind']=='wait'])==2
    assert not hasattr(S.QuarantinedRVCandidate(json.dumps(d)),'kernel_source')
    try:S.QuarantinedRVCandidate(json.dumps(d)).executable_source()
    except PermissionError:pass
    else:raise AssertionError('quarantined executable escape')
    positive.append({'width':width,'reference_sha256':raw_sha(normal.kernel_source),
        'candidate_sha256':d['candidate_sha256'],'structure':pr['check']['structure'],
        'kernel':d['validation']['status'],'host':d['host_handoff']['host_status']})
    if width==32: saved=(g,pr,deepcopy(d))

g,pr,d=saved
p,c=g['lifecycle'],g['capability_contract'];q,ctx=pr['plan'],pr['context']
v=verify_plan(p,q,c,ctx)
args=[p,q,c,ctx,v,pr['reference'],pr['evidence'],pr['rules'],d]
assert check_is_current(pr['check'],*args)
# A maliciously fresh output identity is insufficient: inspect the actual text.
def rebind(text):
    mutated=deepcopy(d);newctx=deepcopy(ctx)
    mutated['candidate_source']=text;mutated['candidate_sha256']=raw_sha(text)
    mutated['code_identity']['candidate_C']=raw_sha(text)
    newctx['verification_goal']['code_identity']=deepcopy(mutated['code_identity'])
    nv=verify_plan(p,q,c,newctx)
    mutated['validation']=nv.as_dict();mutated['host_handoff']=nv.as_dict()['host_handoff']
    mutated['inputs']=[digest(x) for x in (p,q,c,newctx,pr['reference'],pr['evidence'],pr['rules'])]
    return [p,q,c,newctx,nv,pr['reference'],pr['evidence'],pr['rules'],mutated]
text=d['candidate_source']
line0='  rvt_sync_i(TILELANG_RV_UNBOUND_TAG_0, TILELANG_RV_UNBOUND_ENGINE_0);\n'
line1='rvt_sync_i(TILELANG_RV_UNBOUND_TAG_1, TILELANG_RV_UNBOUND_ENGINE_1);\n'
assert line0 in text and line1 in text
mutations={
    'missing_middle_wait':text.replace(line0,''),
    'late_wait':text.replace(line0,'').replace('  rvt_dma_st(32, 8);\n','  rvt_dma_st(32, 8);\n'+line0),
    'numeric_tag':text.replace('TILELANG_RV_UNBOUND_TAG_0','0xdeadbeef'),
    'numeric_engine':text.replace('TILELANG_RV_UNBOUND_ENGINE_0','0'),
    'wrong_descriptor':text.replace('rvt_gr(32,','rvt_gr(33,',1),
    'wrong_operand':text.replace('rvt_dma_ld(9, 32)','rvt_dma_ld(8, 32)',1),
    'wrong_address':text.replace('.addr = 0,','.addr = 64,',1),
    'duplicate_issue':text.replace('  rvt_dma_ld(9, 32);\n','  rvt_dma_ld(9, 32);\n'*2,1),
    'missing_issue':text.replace('  rvt_dma_st(32, 8);\n',''),
    'missing_drain':text.replace(line1,''),
    'wrong_drain_parameters':text.replace(line1,line0),
    'compile_guard_removed':text[len(S.GUARD):],
    'preprocessor_disables_wait':text.replace(line0,'#if 0\n'+line0+'#endif\n'),
    'preprocessor_changes_parameter':text.replace(S.GUARD,S.GUARD+'#define TILELANG_RV_UNBOUND_TAG_0 1\n'),
    'extra_statement':text.replace(line0,line0+'  scalar_unknown();\n'),
    'changed_ABI':text.replace('const void * args','void * args'),
}
negatives=[]
for name,changed in mutations.items():
    assert changed!=text,name
    a=rebind(changed);r=check_candidate(*a)
    assert r['structure']!='MATCHED_UNBOUND_WAIT_DRAFT', (name,r)
    assert not r['execution_allowed']
    assert not check_is_current(pr['check'],*a)
    negatives.append({'name':name,'result':r})
# Plan wait coverage/order/binding checks cannot be bypassed by old validation.
for label,change in [('future_wait',lambda x:x['events'][2]['covers'].append(q['events'][4]['task'])),
                     ('lost_final_coverage',lambda x:x['events'][5]['covers'].pop()),
                     ('changed_consumers',lambda x:x.update(final_consumers=['device'])),
                     ('changed_version',lambda x:x['allocations'][next(iter(x['allocations']))].update(version=1))]:
    nq=deepcopy(q);change(nq);a=list(args);a[1]=nq
    r=check_candidate(*a);assert r['status']=='INVALID',(label,r)
    negatives.append({'name':label,'result':r})
# Refresh the plan certificate and handoff as well. Structural coverage must
# still be checked, rather than relying solely on the stale-certificate guard.
for label,covers in [('fresh_future_coverage',[q['events'][1]['task'],q['events'][4]['task']]),
                     ('fresh_missing_final_coverage',[q['events'][1]['task']])]:
    nq=deepcopy(q);nq['events'][2 if 'future' in label else 5]['covers']=covers
    nv=verify_plan(p,nq,c,ctx);nd=deepcopy(d)
    nd['validation']=nv.as_dict();nd['host_handoff']=nv.as_dict().get('host_handoff')
    nd['inputs']=[digest(x) for x in (p,nq,c,ctx,pr['reference'],pr['evidence'],pr['rules'])]
    r=check_candidate(p,nq,c,ctx,nv,pr['reference'],pr['evidence'],pr['rules'],nd)
    assert 'global_prefix_wait_coverage_mismatch' in r['violations'],r
    negatives.append({'name':label,'result':r})
for field in ('sdk_id','runtime_mode'):
    nc=deepcopy(c);nc['scope'][field]='changed';a=list(args);a[2]=nc
    r=check_candidate(*a);assert r['status']=='INVALID'
    negatives.append({'name':field+'_changed','result':r})
nd=deepcopy(d);nd['host_handoff']['outputs'].clear();a=list(args);a[-1]=nd
assert check_candidate(*a)['status']=='INVALID'
nr=deepcopy(pr['rules']);nr['tag_rule']='caller asserted safe';a=list(args);a[-2]=nr
assert check_candidate(*a)['status']=='INVALID'
# Independent checker still works when producer entry points are sabotaged.
old=S.serial_plan
S.serial_plan=lambda *_: (_ for _ in ()).throw(AssertionError('producer must not prove itself'))
try:assert check_candidate(*args)['structure']=='MATCHED_UNBOUND_WAIT_DRAFT'
finally:S.serial_plan=old
save(WORK,'counterexamples.json',negatives)

# Failure, explicit unsupported noalias Add/multi-tile and unknown control
# retain the exact normal C. No native candidate is generated for these cases.
for f in (make('add',1).with_attr('tir.noalias',True),make('copy',2).with_attr('tir.noalias',True)):
    a=compile_(f,rv_taskgraph='explain',rv_lowering_preview='draft')
    assert a.kernel_source==compile_(f).kernel_source
    assert a.rv_analysis['lowering_preview']['status']=='lowering_not_available'
f=make().with_attr('tir.noalias',True);normal=compile_(f)
# A constant branch may disappear in ordinary lowering; the pilot must still
# reject that unsupported original control shape, rather than silently expand.
branched=f.with_body(tvm.tir.IfThenElse(tvm.tir.IntImm('bool',1),f.body,None))
branch_result=compile_(branched,rv_taskgraph='explain',rv_lowering_preview='draft')
assert branch_result.kernel_source==compile_(branched).kernel_source
assert branch_result.rv_analysis['lowering_preview']['status']=='lowering_not_available'

old=S.lower_candidate
S.lower_candidate=lambda *_args,**_kw: (_ for _ in ()).throw(RuntimeError('injected lowering failure'))
try:
    failed=compile_(f,rv_taskgraph='explain',rv_lowering_preview='draft')
    assert failed.kernel_source==normal.kernel_source
    assert failed.rv_analysis['lowering_preview']['status']=='lowering_not_available'
finally:S.lower_candidate=old
for opts in ({'rv_lowering_preview':'apply'},{'rv_lowering_preview':'draft'}):
    try:compile_(f,**opts)
    except ValueError:pass
    else:raise AssertionError('unexpected application or implicit explain')
IDENTITY['namespaces']={k:os.readlink('/proc/self/ns/'+k) for k in ('mnt','pid','net','ipc','user')}
IDENTITY['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
IDENTITY['loaded_shared_objects']=sorted({line.split()[-1] for line in open('/proc/self/maps') if '.so' in line and '/' in line})
assert not any(any(x in path.lower() for x in ('libtpuv7','emulator','libtorch','libcuda')) for path in IDENTITY['loaded_shared_objects'])
save(WORK,'identity.json',IDENTITY)
save(WORK,'results.json',{'legacy_cases':results,'positive_drafts':positive,'actual_C_mutations':len(mutations),
    'counterexamples':len(negatives),'failure_preserves_C':True,'device_execution':0,'cmodel_execution':0})
print(json.dumps({'legacy_cases':results,'positive_drafts':positive,'actual_C_mutations':len(mutations)}))
