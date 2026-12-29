# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Typed queue probes, with materialized scale and dequantization.

This interface produces source and a logical contract. Hardware order and
wait coverage require an independent inspection of the actual object.
"""
import re
from .rv_stream_plan import require


def prepare(name, mode, *, ranks=1, tasks=1, partner='matrix', shift=False):
    """Use one independent pointwise scale table per panel of weights."""
    require(re.fullmatch('[a-z][a-z0-9_]{1,30}', name), 'entry')
    require(type(tasks) is type(ranks) is int and ranks in (1, 2, 4) and
            tasks in (1, 2, 4, 8, 16) and tasks % ranks == 0, 'partition')
    require(partner in ('load', 'matrix', 'chain') and
            mode in ('H', 'A', 'B', 'serial', 'AB', 'BA'), 'mode')
    chain = partner == 'chain'
    require((tasks == ranks == 1 and not shift) or chain, 'single rank pair')
    require(type(shift) is bool and (not shift or ranks == tasks == 4), 'interleave')
    require(not chain or mode == 'AB', 'chain order')
    width, k = 256, 2048
    a = chain or mode not in ('H', 'B')
    b = chain or mode not in ('H', 'A')
    x_tiles = 1 if chain else 3
    sizes = [x_tiles * tasks * width * k, tasks * width * k, tasks * 32]
    outputs = [('product', width)] if chain else [('identity', k)]
    if not chain:
        if a:
            outputs.append(('product' if partner == 'matrix' else 'copy', width if partner == 'matrix' else k))
        if b:
            outputs.append(('scaled', k))
    columns = sum(length for _, length in outputs)
    sizes.append(tasks * width * columns)
    code = ['#include "ppl.h"', 'using namespace ppl;',
            '__KERNEL__ void '+name+'(bf16* x, fp8e4m3* w, bf16* scale, bf16* y) {',
            f'  ppl::set_core_num({ranks});', '  int rank = ppl::get_core_index();',
            f'  if (rank >= {ranks}) return;']
    def emit(*lines):
        code.extend('  '+line for line in lines)
    for var, typ, shape in [('x', 'bf16', (1, tasks * x_tiles * width, 1, k)),
                            ('w', 'fp8e4m3', (1, tasks * width, 1, k)),
                            ('scale', 'bf16', (2 * tasks, 1, 16, 1)),
                            ('y', 'bf16', (1, tasks * width, 1, columns))]:
        emit('dim4 g_'+var+' = {'+', '.join(map(str, shape))+'};',
             f'auto p_{var} = gtensor<{typ}>(g_{var}, GLOBAL, {var});')
    emit('dim4 block = {1, 256, 1, 2048};', 'dim4 factors = {2, 1, 16, 1};',
         'dim4 groups = {2, 128, 16, 128};', 'dim4 dst = {1, 256, 1, 256};',
         f'for (int turn=0; turn<{tasks//ranks}; ++turn) {{',
         f'int row = (rank*{tasks//ranks}+turn)*256;',
         f'int base = row*{x_tiles};')
    def load(v, offset, var='x', shape='block', typ='bf16'):
        emit(f'dim4 o_{v} = {{'+offset+'};', f'auto {v} = make_tensor<{typ}>({shape}, {shape});',
             f'dma::load({v}, p_{var}.sub_view({shape}, o_{v}));')
    def raw():
        load('bytes_w', '0, row, 0, 0', 'w', typ='fp8e4m3')
        load('s', 'row/128, 0, 0, 0', 'scale', 'factors')
    def dq():
        emit('auto decode = make_tensor<bf16>(block, block);',
             'tiu::cast(decode, bytes_w, RM_HALF_TO_EVEN);',
             'auto scaled = make_tensor<bf16>(block, block);',
             'tiu::fmul(scaled.view(groups), decode.view(groups), s.view(factors));')
    def matrix(right):
        emit('auto acc = make_tensor<fp32>(dst, dst);',
             f'tiu::fmm2(acc, left, {right}, false, true, false, false, false, DT_FP32);')
    if chain:
        if shift:
            emit('auto left = make_tensor<bf16>(block, block);',
                 'auto bytes_w = make_tensor<fp8e4m3>(block, block);',
                 'auto s = make_tensor<bf16>(factors, factors);',
                 'dim4 o = {0, row, 0, 0};', 'dim4 f = {row/128, 0, 0, 0};')
            x = 'dma::load(left, p_x.sub_view(block, o));'
            w = ['dma::load(bytes_w, p_w.sub_view(block, o));',
                 'dma::load(s, p_scale.sub_view(factors, f));']
            emit('if (rank%2==0) {', x, *w, '} else {', *w, x, '}')
        else:
            load('left', '0, base, 0, 0')
            raw()
        dq()
        matrix('scaled')
    else:
        load('identity', '0, base, 0, 0')
        if a and partner == 'matrix':
            load('left', '0, base+256, 0, 0')
            load('right', '0, base+512, 0, 0')
        emit('ppl::tpu_poll();')
        for op in {'serial': 'A!B', 'H': ''}.get(mode, mode):
            if op == '!':
                emit('ppl::tpu_poll();')
            elif op == 'A':
                if partner == 'load':
                    load('copy', '0, base+256, 0, 0')
                else:
                    matrix('right')
            elif op == 'B':
                raw()
                dq()
        emit('ppl::tpu_poll();')
    col = 0
    for var, length in outputs:
        shape = 'block'
        if var == 'product':
            shape = 'dst'
            emit('auto product = make_tensor<bf16>(dst, dst);',
                 'tiu::cast(product, acc, RM_HALF_TO_EVEN);')
        emit(f'dim4 out_{var} = {{0, row, 0, {col}}};',
             f'dma::store(p_y.sub_view({shape}, out_{var}), {var});')
        col += length
    emit('}', '}')
    doc = dict(schema=1, execution_allowed=False, op='w8a16', cores=ranks,
               tile=[width, width, k], partner=partner, mode=mode, tasks=tasks,
               shift=shift, elements=sizes, outputs=outputs, columns=columns,
               scale_group=[128, 128], rounding=['bf16', 'fp32', 'bf16'])
    return doc, '\n'.join(code)+'\n'
