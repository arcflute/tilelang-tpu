# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Compiler-only integration through the isolated RV analysis bootstrap."""
from test_rv_pair_subset_integration import options, policy  # noqa: F401
from test_rv_mixed_integration import tvm, T, compile_one
from tilelang.engine.rv_stream_panel_nt import generate
from tilelang.engine.rv_stream_iterations import proposals, iteration_events, bind_descriptors


@T.prim_func
def full_k(X: T.Tensor((512, 1024), 'float16'), W: T.Tensor((1280, 1024), 'float16'),
           Y: T.Tensor((512, 1280), 'float16')):
    with T.Kernel(1, is_cpu=True):
        x = T.alloc_shared((64, 1024), 'float16')
        w = T.alloc_shared((128, 1024), 'float16')
        a = T.alloc_shared((64, 128), 'float32')
        y = T.alloc_shared((64, 128), 'float16')
        for i in T.serial(8):
            for j in T.serial(10):
                T.ppl_copy(X[i*64, 0], x)
                T.ppl_copy(W[j*128, 0], w)
                T.ppl_gemm(x, w, a, transpose_B=True, accumulate=False)
                T.ppl_copy(a, y)
                T.ppl_copy(y, Y[i*64, j*128])


def run():
    originals = []
    lookup = tvm._ffi.get_global_func

    def observe(name, *args, **kwargs):
        fn = lookup(name, *args, **kwargs)
        if name != 'target.build.tilelang_tpu':
            return fn

        def capture(*args):
            result = fn(*args)
            originals.append(args[0])
            return result

        return capture

    tvm._ffi.get_global_func = observe
    kernel = full_k.with_attr('tir.noalias', True)
    try:
        ordinary = compile_one('first', kernel).kernel_source
    finally:
        tvm._ffi.get_global_func = lookup
    module = originals[-1]
    options = dict(groups=2, cluster=[4, 1], wave=2, slots_out=2, merge=2,
                   defer=True, layout=2, keep='X')

    def lower(**extra):
        return generate(module, 'nttest', 4, **{**options, **extra})

    control, _, old = lower()
    schedules = set()
    for candidate in proposals(control):
        plan, native, text = lower(n_pipeline=candidate)
        pol = plan['n_pipeline']
        f = next(iter(native.functions.values()))
        for key, addr in plan['addresses'].items():
            assert int(f.attrs['tilelang.tpu.lmem.address.'+key]) == addr
        for rank in range(4):
            events = iteration_events(plan, rank, pol)
            bound = bind_descriptors(events, plan['descriptor_epoch'])
            assert sum(e['drain'] for e in bound) == 10
            assert sum(e['kind'] == 'weight' for e in events) == 5
        for source in text.values():
            assert source.count('rvt_dma_ld(') == 9
            assert source.count('rvt_dma_st(') == 10
            assert source.count('rvt_fmm2_nt(') == 20
        schedules.add(tuple(i for i, _ in pol['sequence']))
    assert len(schedules) == 5
    for change in (dict(layout=0), dict(prefix=1), dict(order='column'), dict(merge=1)):
        try:
            lower(n_pipeline=dict(versions=2, after_nt=1), **change)
        except ValueError:
            pass
        else:
            raise AssertionError('unexpectedly accepted')
        assert lower()[2] == old
    assert compile_one('last', kernel).kernel_source == ordinary
    print('Native allocation, distinct placements and fallback verified.')


if __name__ == '__main__':
    run()
