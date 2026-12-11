# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Live compiler/native refusal boundaries using a saved, actual N2 module."""
from rv_offline import setup
T,tvm,lower,WORK,IDENTITY=setup()
from copy import deepcopy
import json
from tilelang.engine import rv_shadow_schedule as S, rv_shadow_schedule_check as C
from tilelang.engine.rv_model_binding import REVIEWED_BUILDS
from tilelang.engine.rv_wait_binding import RULE
def read(name):return json.loads((WORK/'probe'/name).read_text())
shadow=read('schedule_result.json');spec=read('request_source.json')['spec']
wait=read('wait_result.json');module=tvm.ir.load_json((WORK/'probe/input.ir.json').read_text())
assigned=tvm.ir.load_json(shadow['schedule_after_address'])
facts=C.read_schedule(assigned,shadow['reference_facts'],spec['program'])
events=S.native_events(spec['program'],shadow['rebound_plan'])
calls=S.source_calls(assigned,facts,spec['program'])
native=tvm._ffi.get_global_func('target.describe.tilelang_rv_conditional_model_wait')
target=tvm.target.Target('tpu -mcpu=bm1690e -tpu-programming-model=rv')
rows=[]
for label,change,rule in [
    ('unreviewed_rule',lambda x:None,'unknown'),
    ('missing_cover',lambda x:x[4].update(covers='0'),RULE),
    ('future_cover',lambda x:x[4].update(covers='0,1,2'),RULE),
    ('missing_final',lambda x:x.pop(),RULE),
]:
    e=deepcopy(events);change(e)
    try:native(assigned,target,tvm.runtime.convert(e),tvm.runtime.convert(calls),rule)
    except Exception as exc:rows.append({'name':label,'native_refused':True,'exception':type(exc).__name__})
    else:raise AssertionError(label)
# Same process successfully recovers after all native rejections.
text=str(native(assigned,target,tvm.runtime.convert(events),tvm.runtime.convert(calls),RULE)['source'])
assert text==wait['bound_source']
options={'rv_taskgraph':'explain','rv_plan_preview':'async_bounded','rv_mapping_preview':'describe',
         'runtime_only':True,'runtime_mode':'cmodel','target':str(target)}
identity={k:IDENTITY[k] for k in ('compiler_library','compiler_sha256','tvm_library','tvm_sha256')}
# Loading a serialized input is a new TIR identity. Rebuild its request through
# the actual compiler, rather than reusing the saved module's old selectors.
from tilelang.engine import rv_async_proposals as A, rv_backend_mapping as B
probe=lower(module,**options,rv_mapping_source_identity=identity)
g=probe.rv_analysis
sp,sc,sx=A.async_synthetic_projection(g['lifecycle'],capacity=262144,budget=1024,
    outstanding=2,wait_coverage='all_prior_tasks',capture_at_issue=True)
preview=A.propose_async_plans(sp,sc,sx)
mapping=B.describe_candidates(sp,sc,sx,preview,real_origin={'program':g['lifecycle'],
    'code':g['mapping_preview']['code_observation']},ir_index=g['allocation_use_index'])
spec={'program':sp,'plan':preview['candidates'][1]['plan'],'contract':sc,'context':sx,
      'requirements':mapping['candidates'][1]['storage_requirements']}
real=wait['real_observation']
real_spec={k:deepcopy(real[k]) for k in ('program','plan','contract','context')}
real_spec['requirements']=deepcopy(spec['requirements'])
got=lower(module,**options,rv_shadow_schedule=real_spec,rv_model_wait_binding={'builds':REVIEWED_BUILDS},
          rv_mapping_source_identity=identity)
assert got.kernel_source==(WORK/'probe/R.c').read_text()
assert got.rv_analysis['shadow_schedule']['event_check']['status']=='UNKNOWN'
assert got.rv_analysis['model_wait_binding']['counts']['native_texts']==0
rows.append({'name':'real_UNKNOWN_no_synthetic_fallback','result':got.rv_analysis['model_wait_binding']})
fake=deepcopy(identity);fake['compiler_sha256']='0'*64
bad=lower(module,**options,rv_shadow_schedule=spec,rv_model_wait_binding={'builds':REVIEWED_BUILDS},
          rv_mapping_source_identity=fake)
assert bad.kernel_source==got.kernel_source
assert bad.rv_analysis['model_wait_binding']['status']=='WAIT_BINDING_REJECTED'
assert 'loaded CPU' in str(bad.rv_analysis['model_wait_binding']['diagnostics'])
rows.append({'name':'caller_library_identity_cannot_attest','result':bad.rv_analysis['model_wait_binding']})
# Inject a definite validator result at the real-scope seam only. This tests
# INVALID precedence, not an SDK counterexample or a synthetic semantic fact.
from unittest.mock import patch
from tilelang.engine import rv_plan_verify as validator
verify=validator.verify_plan
def known_invalid(p,q,c,ctx):
    import inspect
    actual=verify(p,q,c,ctx)
    caller=inspect.currentframe().f_back
    if (caller.f_code.co_filename.endswith('/rv_wait_binding.py') and
            caller.f_code.co_name=='preview_safely' and ctx.get('domain')=='real' and
            str(p['scope'].get('sdk_id','')).startswith('reviewed-model-builds-')):
        class Result:
            def as_dict(self):
                d=actual.as_dict();d['status']='INVALID'
                d['violations'].append({'rule':'injected_definite_violation'})
                return d
        return Result()
    return actual
with patch.object(validator,'verify_plan',new=known_invalid):
    invalid=lower(module,**options,rv_shadow_schedule=spec,rv_model_wait_binding={'builds':REVIEWED_BUILDS},
                  rv_mapping_source_identity=identity)
assert invalid.kernel_source==got.kernel_source
(WORK/'INJECTED_INVALID.json').write_text(json.dumps(invalid.rv_analysis['model_wait_binding'],indent=2)+'\n')
(WORK/'INJECTION_SHADOW.json').write_text(json.dumps(invalid.rv_analysis['shadow_schedule'],indent=2)+'\n')
assert invalid.rv_analysis['model_wait_binding']['real_backend_admission']=='INVALID'
assert invalid.rv_analysis['model_wait_binding']['counts']['native_texts']==0
rows.append({'name':'INVALID_precedes_unknown_conditions','result':invalid.rv_analysis['model_wait_binding']})
(WORK/'RESULTS.json').write_text(json.dumps({'tests':rows,'compiler_calls':4,'direct_native_calls':5,
    'native_rejections':4,'successful_direct_native_recovery':1,'execution_allowed':False},indent=2)+'\n')
(WORK/'IDENTITY.json').write_text(json.dumps(IDENTITY,indent=2)+'\n')
print('PASS: four native refusals, one native recovery, three compilation refusal paths',flush=True)
