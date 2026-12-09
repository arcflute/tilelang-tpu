# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Recheck saved REAL compiler observations after semantic C mutations.

No compiler/runtime loads. Refresh association fragments and evidence so the
failures must concern operands/strides/configuration, not stale source hashes.
"""
import argparse,importlib,json,sys,types
from copy import deepcopy
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument('--artifacts',type=Path,required=True)
parser.add_argument('--m9-controls',type=Path,required=True)
args=parser.parse_args()
repo=Path(__file__).resolve().parents[3]
pkg=types.ModuleType('_rv_artifact_test');pkg.__path__=[str(repo/'tilelang/engine')]
sys.modules[pkg.__name__]=pkg
W=importlib.import_module(pkg.__name__+'.rv_wait_constraints')
E=importlib.import_module(pkg.__name__+'.rv_evidence')
C=importlib.import_module(pkg.__name__+'.rv_contracts')
P=importlib.import_module(pkg.__name__+'.rv_copy_contracts')
B=importlib.import_module(pkg.__name__+'.rv_model_binding')
x=json.loads((args.artifacts/'N2_W32/analysis.json').read_text())
results=[]
for label,before,after,rule in (
    ('offset','(i * 32)','(i * 32 + 1)','GMEM_view_offset_mismatch'),
    ('stride','.stride = {256, 64, 64, 1}', '.stride = {128, 32, 32, 1}','GMEM_view_stride_mismatch'),
    ('descriptor','rvt_gr(32,','rvt_gr(33,','configuration_state_mismatch')):
    p,ctx,ref=[deepcopy(x[k]) for k in ('program','context','reference')]
    assert before in ref['source']
    ref['source']=ref['source'].replace(before,after)
    for e in ref['events']:
        if 'emitted_c' in e:e['emitted_c']=e['emitted_c'].replace(before,after)
    for t in p['tasks']:t['source']['emitted_c']=t['source']['emitted_c'].replace(before,after)
    p['scope']['code_id']='generated-C-sha256:'+E.raw_sha(ref['source'])
    ctx['scope']=deepcopy(p['scope']);ctx['resources']['scope']=deepcopy(p['scope']);ctx['resources']['program_digest']=C.digest(p)
    c=P.copy_issue_contract(p,ctx,B.REVIEWED_BUILDS);b=W.serial_analysis_plan(p);ctx=W.analysis_context(p,b,ctx,ref)
    ev=E.collect_evidence(p,c,ctx,code=ref).as_dict()
    r=W.check_wait_change(p,b,b,c,ctx,ref,ev).as_dict()
    observation=r['reference_observation']
    assert r['status']=='INVALID'
    assert any(v.startswith(rule) for v in observation['violations']),observation
    assert not any('fragment_not' in v or 'identity' in v for v in observation['violations'])
    assert not r['evidence_admission']['violations']
    results.append({'mutation':label,'status':r['status'],'violations':observation['violations']})
Old=importlib.import_module(pkg.__name__+'.rv_wait_elision_check')
controls=[]
for n in (1,2,5,8):
    x=json.loads((args.artifacts/f'N{n}_W32/analysis.json').read_text())
    prior=json.loads((args.m9_controls/f'N{n}_W32/preview.json').read_text())
    proof=Old.check_wait_elision(*[prior[k] for k in ('baseline','plan','context','evidence','semantics','rules','candidate')])
    assert proof['structure']=='MATCHED_WAIT_ELIDED_MODEL_TEXT'
    # M10's default control is C0-style. Also consume the actual, independently
    # checked M9 C1 plan: it has body waits and NO wrapper rescue wait.
    p,c,ref=[x[k] for k in ('program','contract','reference')]
    b=deepcopy(prior['plan'])
    assert b['program_digest']==C.digest(p)
    ctx=W.analysis_context(p,b,x['context'],ref)
    ev=E.collect_evidence(p,c,ctx,code=ref).as_dict()
    retained=W.check_wait_change(p,b,b,c,ctx,ref,ev).as_dict()
    assert retained['status']=='UNKNOWN' and not retained['violations']
    q=deepcopy(b);assert q['events'][-1]['kind']=='wait';q['events'].pop()
    rejected=W.check_wait_change(p,b,q,c,ctx,ref,ev).as_dict()
    assert rejected['status']=='INVALID'
    assert any(v['rule']=='completion_not_established' for v in rejected['violations'])
    controls.append({'N':n,'actual_C1_sha256':prior['candidate']['candidate_sha256'],
                     'retained':retained['status'],'delete_final_body_wait':rejected['status'],
                     'violations':rejected['violations']})
print(json.dumps({'mutations':results,'M9_C1_controls':controls,'runtime_executions':0},indent=2))
