# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Compiler only. Use the custom rv_offline bootstrap in an isolated work root."""
from unittest.mock import patch

from test_rv_pair_subset_integration import options, policy
from test_rv_mixed_integration import tvm, T, WORK, compile_one, save
from tilelang.engine import rv_mixed_preview as preview
from tilelang.engine.rv_binary_panels import generate


def kernel(op, panels):
    @T.prim_func
    def example(A: T.Tensor((panels * 64, 2048), 'float16'),
                B: T.Tensor((panels * 64, 2048), 'float16'),
                C: T.Tensor((panels * 64, 2048), 'float16')):
        with T.Kernel(1, is_cpu=True):
            x = T.alloc_shared((64, 512), 'float16')
            y = T.alloc_shared((64, 512), 'float16')
            z = T.alloc_shared((64, 512), 'float16')
            for row in T.serial(panels):
                for i in T.serial(4):
                    T.ppl_copy(A[row * 64, i * 512], x)
                    T.ppl_copy(B[row * 64, i * 512], y)
                    if op == 'sub':
                        T.ppl_subtract(z, x, y)
                    elif op == 'mul':
                        T.ppl_mul(z, x, y)
                    else:
                        T.ppl_add(z, x, y)
                    T.ppl_copy(z, C[row * 64, i * 512])
    return example.with_attr('tir.noalias', True)


def reject(fn):
    try:
        fn()
    except (ValueError, tvm.error.TVMError, RuntimeError):
        return
    raise AssertionError('invalid panel accepted')


def run():
    sink = 'target.describe.tilelang_rv_binary_comparison_v2'
    ordinary = 'target.build.tilelang_tpu'
    calls = {}
    lookup = tvm._ffi.get_global_func

    def observe(name, *args, **kwargs):
        method = lookup(name, *args, **kwargs)
        if name not in (sink, ordinary):
            return method

        def keep(*params):
            result = method(*params)
            calls.setdefault(name, []).append(params)
            return result
        return keep

    with patch.object(tvm._ffi, 'get_global_func', observe):
        control = compile_one('off', kernel('add', 1)).kernel_source
        explained = compile_one('panel', kernel('add', 1), rv_taskgraph='explain')
        assert explained.kernel_source == control and sink not in calls
        template, target = calls[ordinary][-1]
        opts = preview._options(dict(scenario='P0', budget=4096, credits=2, reserved=[], adaptive=True,
                                     descriptor_pool=options(24576, 3)['descriptor_pool'],
                                     class_limits=dict(tensor_dma=1, tensor_arithmetic=1)))
        graph, contract, ctx = preview.project(explained.rv_analysis['lifecycle'], opts)
        plans, stats = preview.beam(graph, contract, ctx, opts)
        assert plans and not stats['limited']
        save(WORK / 'search.json', stats)

        def emit(op, chosen=plans[0], sites='FFF'):
            return generate(full, panel, target, op, template, graph, chosen, policy(sites, 3))

        for op in ('add', 'sub', 'mul'):
            compile_one('inner', kernel(op, 1))
            panel, _ = calls[ordinary][-1]
            compile_one('full', kernel(op, 32))
            full, _ = calls[ordinary][-1]
            proof = emit(op)
            assert proof['selection']['mask'] == '111' and proof['execution_allowed'] is False
            for domain in ('board', 'model'):
                for variant, count in [('S', 5), ('G', 14)]:
                    text = proof[domain][variant]['source']
                    assert text.count('rvt_sync_i(') == count  # S keeps the inner loop.
                    assert 'TILELANG_RV_PANEL_TEST' in text and 'panel_row += 64' in text
                    assert text.count('panel_row * 2048 * 2') == 3
                    assert 'rvt_f' + op + '(10, 8, 9)' in text
                    (WORK / f'{op}.{variant}.{domain}.c').write_text(text)

        reject(lambda: emit('sub'))
        reject(lambda: emit('mul', sites='FUF'))
        reject(lambda: emit('mul', dict(plans[0], program_digest='0' * 64)))
        native = lookup(sink)
        serial, grouped = calls[sink][-2:]
        reject(lambda: lookup('target.describe.tilelang_rv_binary_comparison_v1')(*grouped))
        for i, value in [(2, 'bad'), (3, 'rv-binary-comparison-v1'), (4, 'P'), (5, 'sub'),
                         (6, 'default'), (7, proof['events'][:-1]), (8, []),
                         (9, dict(proof['header'], mask='101')), (10, [])]:
            request = list(grouped)
            request[i] = tvm.runtime.convert(value) if isinstance(value, (list, dict)) else value
            reject(lambda: native(*request))

        # Re-serialize a malformed module to rule out a rejection solely by image hash.
        def collapse(node):
            if isinstance(node, tvm.tir.BufferLoad) and node.buffer.scope() == 'global':
                return tvm.tir.BufferLoad(node.buffer, [node.indices[0], tvm.tir.const(0, 'int32')])
            return None

        gv, = panel.functions
        f = panel[gv]
        body = tvm.tir.stmt_functor.ir_transform(f.body, None, collapse)
        bad = tvm.IRModule({gv: f.with_body(body)}, attrs=panel.attrs)
        reject(lambda: native(bad, target, tvm.ir.save_json(bad), *serial[3:]))
        assert str(native(*grouped)['source']) == proof['model']['G']['source']
        assert compile_one('after', kernel('add', 1)).kernel_source == control
        print('Panel sources, ordered bindings, rejection and recovery verified.')


if __name__ == '__main__':
    run()
