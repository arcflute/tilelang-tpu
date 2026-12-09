# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Focused real-IR scope/fallback and positional API compatibility checks."""
from rv_offline import setup
T,tvm,lower,WORK,IDENTITY=setup()
import inspect,json
from tilelang.engine.rv_serial_lowering import check_ir_scope
from tilelang.engine.rv_model_binding import REVIEWED_BUILDS


def make(n,add=False,tail=0):
    @T.prim_func
    def example(A:T.Tensor((4,32*n+tail),'float16'),B:T.Tensor((4,32*n+tail),'float16'),C:T.Tensor((4,32*n+tail),'float16')):
        with T.Kernel(1,is_cpu=True):
            x=T.alloc_shared((4,32),'float16')
            for i in T.serial(n):
                T.ppl_copy(A[0,i*32],x)
                if add:T.ppl_add(x,x,x)
                T.ppl_copy(x,C[0,i*32])
    return example.with_attr('tir.noalias',True)


@T.prim_func
def dynamic(A:T.Tensor((4,32),'float16'),C:T.Tensor((4,32),'float16'),n:T.int32):
    with T.Kernel(1,is_cpu=True):
        x=T.alloc_shared((4,32),'float16')
        for i in T.serial(n):
            T.ppl_copy(A,x)
            T.ppl_copy(x,C)


target='tpu -mcpu=bm1690e -tpu-programming-model=rv'
def compile_(f,**kw):return lower(f,target=target,runtime_only=True,runtime_mode='cmodel',**kw)
for f in (make(2,add=True),make(2,tail=1),make(9),make(2).with_attr('tir.noalias',False)):
    a=compile_(f)
    b=compile_(f,rv_taskgraph='explain',rv_body_wait_analysis='obligations',rv_model_build_identity=REVIEWED_BUILDS)
    assert a.kernel_source==b.kernel_source
    assert b.rv_analysis['body_wait_analysis']['status']=='body_wait_analysis_unavailable'
    h=compile_(f,rv_taskgraph='explain',rv_config_hoist_preview='obligations',rv_model_build_identity=REVIEWED_BUILDS)
    assert h.kernel_source==a.kernel_source
    assert h.rv_analysis['config_hoist_preview']['status']=='config_hoist_unavailable'
for f in (dynamic.with_attr('tir.noalias',True),make(0)):
    mod=tvm.IRModule({'example':f})
    try:check_ir_scope(mod,mod,max_iterations=8)
    except ValueError:pass
    else:raise AssertionError('unsupported dynamic/zero loop accepted')
# Preserve every old positional parameter; append only the new option.
params=list(inspect.signature(lower).parameters)
assert params[-3:]==['rv_model_build_identity','rv_body_wait_analysis','rv_config_hoist_preview']
f=make(1)
a=compile_(f)
b=lower(f,target,None,True,False,False,'cmodel','explain','off',None,'off',None,'off',REVIEWED_BUILDS,'obligations')
assert a.kernel_source==b.kernel_source and b.rv_analysis['body_wait_analysis']['status']=='BODY_WAIT_OBLIGATIONS'
(WORK/'results.json').write_text(json.dumps({'C_fallbacks':8,'IR_scope_rejections':2,'positional_compatibility':True,'runtime_executions':0},indent=2))
(WORK/'identity.json').write_text(json.dumps(IDENTITY,indent=2))
