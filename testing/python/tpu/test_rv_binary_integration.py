# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Opt-in, CPU compiler only. Run under rv_offline with RV_MIXED_TEST_SET=custom."""
from unittest.mock import patch

from test_rv_pair_subset_integration import options, policy
from test_rv_mixed_integration import tvm, T, WORK, compile_one, save
from tilelang.engine.rv_binary_comparison import generate


def binary(op):
    @T.prim_func
    def example(A: T.Tensor((4, 160), 'float16'), B: T.Tensor((4, 160), 'float16'),
                C: T.Tensor((4, 160), 'float16')):
        with T.Kernel(1, is_cpu=True):
            x = T.alloc_shared((4, 32), 'float16')
            y = T.alloc_shared((4, 32), 'float16')
            z = T.alloc_shared((4, 32), 'float16')
            for i in T.serial(5):
                T.ppl_copy(A[0, i * 32], x)
                T.ppl_copy(B[0, i * 32], y)
                if op == 'sub':
                    T.ppl_subtract(z, x, y)
                elif op == 'mul':
                    T.ppl_mul(z, x, y)
                else:
                    T.ppl_add(z, x, y)
                T.ppl_copy(z, C[0, i * 32])
    return example.with_attr('tir.noalias', True)


def run():
    calls = {}
    lookup = tvm._ffi.get_global_func
    sink = 'target.describe.tilelang_rv_binary_comparison_v1'
    ordinary = 'target.build.tilelang_tpu'
    subset = 'target.describe.tilelang_rv_pair_subset_v1'

    def observe(name, *args, **kwargs):
        method = lookup(name, *args, **kwargs)
        if name not in (sink, ordinary, subset):
            return method

        def keep(*params):
            result = method(*params)
            calls.setdefault(name, []).append(params)
            return result
        return keep

    def reject(fn):
        try:
            fn()
        except (ValueError, tvm.error.TVMError, RuntimeError):
            return
        raise AssertionError('invalid comparison accepted')

    modules = {}
    controls = {}
    with patch.object(tvm._ffi, 'get_global_func', observe):
        for op in ('add', 'sub', 'mul'):
            controls[op] = compile_one('off', binary(op)).kernel_source
            modules[op], target = calls[ordinary][-1]
            (WORK / (op + '.default.c')).write_text(controls[op])
        cfg = options(24640, 4, 11, False)
        cfg['subset_study']['policies'] = [policy('FFFF', 4)]
        actual = compile_one('auto', binary('add'), rv_taskgraph='explain', rv_mixed_preview=cfg)
        assert actual.kernel_source == controls['add'] and sink not in calls
        evidence = actual.rv_analysis['mixed_preview']
        assigned = calls[subset][-1][0]

        def emit(op, domain, source, plan=evidence):
            return generate(source, target, op, modules['add'], assigned, plan, domain)

        for op, source in modules.items():
            for domain in ('model', 'board'):
                records = emit(op, domain, source)
                for role, count in [('S', 5), ('G', 17)]:
                    text = records[role]['source']
                    assert text.count('rvt_sync_i(') == count
                    assert 'rvt_f' + op + '(10, 8, 9)' in text
                    assert '#error TILELANG_RV_BINARY_TEST_ONLY' in text
                    assert 'TPUKERNEL_FUNC_REGISTER(rv85' + role.lower() + op + ')' in text
                    (WORK / f'{op}.{role}.{domain}.c').write_text(text)
                save(WORK / f'{op}.{domain}.json', records['instructions'])

        reject(lambda: emit('sub', 'board', modules['add']))
        reject(lambda: emit('add', 'unknown', modules['add']))
        study = evidence['pair_subset']
        for edit in ({'domain': 'real'}, {'H': False}, {'execution_allowed': True},
                     {'automatic': [dict(study['automatic'][0], mask='0001')]}):
            changed = dict(evidence, pair_subset=dict(study, **edit))
            reject(lambda: emit('add', 'board', modules['add'], changed))

        native = lookup(sink)
        g = calls[sink][-1]
        for i, val in [(2, 'stale'), (3, 'normal'), (4, 'P'), (5, 'sub'), (6, 'default'),
                       (7, []), (8, []), (9, {}), (10, [])]:
            request = list(g)
            request[i] = tvm.runtime.convert(val) if type(val) in (list, dict) else val
            reject(lambda: native(*request))
        assert str(native(*g)['source']) == (WORK / 'mul.G.board.c').read_text()
        assert compile_one('off', binary('mul')).kernel_source == controls['mul']
        print('Comparison sources and default controls verified. 15 rejections.')


if __name__ == '__main__':
    run()
