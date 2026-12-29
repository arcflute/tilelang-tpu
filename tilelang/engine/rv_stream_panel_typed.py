# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Emit PPL tensors from the same finite panel SSA as the NT lowering."""
import re

from .rv_stream_panels import panel_graph
from .rv_stream_plan import require
from .rv_stream_typed import operands


def lower_panels(op, name, shape, tile, ranks, groups, *, pipeline=False, wave=None, ahead=0, merge=1,
                 stagger=False, window=None, tail_distance=None, **policy):
    require(re.fullmatch('[a-z][a-z0-9]{3,12}', name) and type(pipeline) is bool, 'program')
    m, n, k = shape
    h, w, step = tile
    require(op in ('w8a16', 'bias_silu', 'bias') and h in (64, 128) and w in (128, 256),
            'typed tile')
    g = panel_graph(op, shape, tile, ranks, groups, **policy)
    if wave is not None:
        from .rv_stream_waves import arrange
        arrange(g, wave, ahead, stagger=stagger, tail_distance=tail_distance)
    else:
        require(type(ahead) is int and ahead == 0 and stagger is False
                and tail_distance is None, 'missing wave')
    from .rv_stream_panels import output_leases
    stores = output_leases(g, merge, merge)
    if merge > 1:
        g.update(output_leases=stores, join_source='typed-subview')
    if window is not None:
        from .rv_stream_engine import prepare
        require(not pipeline and type(window) is dict and g.get('assembly') != 'strips',
                'explicit order requires unrolled tensors')
        g['engine_window'] = prepare(g, **window)
    abi = operands('bias_silu' if op == 'bias' else op, m, n, k)
    g.update(entry=name, pipeline=pipeline, abi=abi)
    types = {t['name']: t['dtype'] for t in abi}
    dims = dict(x=[1, m, 1, k], w=[1, n, 1, k], y=[1, m, 1, n],
                bias=[1, 1, 1, n], scale=[n//128, 1, k//128, 1])
    parts = ['#include "ppl.h"']
    if op == 'bias_silu':
        parts.append('#include "ppl_wrapper_func.h"')
    emit = parts.append
    sig = ', '.join(t+'* '+key for key, t in types.items())
    emit('using namespace ppl;')
    emit(f'__KERNEL__ void {name}({sig}) {{')
    emit(f'  ppl::set_core_num({ranks});')
    emit('  int rank = ppl::get_core_index();')
    emit(f'  if (rank >= {ranks}) return;')

    def vector(label, values):
        emit('  dim4 '+label+' = {'+', '.join(map(str, values))+'};')

    for key, t in types.items():
        vector('global_'+key, dims[key])
        emit(f'  auto g_{key} = gtensor<{t}>(global_{key}, GLOBAL, {key});')
    vector('dst', [1, h, 1, w])
    if merge > 1:
        vector('joined', [1, h*merge, 1, w])
    rows, cols = g['loops']
    a, b = g['cluster']
    stride = ranks//groups
    j = f'((u%2==0)?v:({cols}-1-v))' if g['walk'] == 'snake' else 'v'
    axes = [('u', rows, 'm', f'(u+(rank/{stride})*{rows})*{h*a}'),
            ('v', cols, 'n', f'({j}+(rank%{stride})*{cols})*{w*b}')]
    if g['walk'] == 'column':
        axes.reverse()
    values = {}
    mode = g.get('assembly')
    # For strips the subviews share a single contiguous BF16 parent.
    destinations = {}
    for join in g['nodes']:
        if join['kind'] == 'assemble':
            for arg in join['args']:
                destinations[arg] = join
    allocated = set()
    for level, (var, bound, coord, formula) in enumerate(axes):
        length = (g['panel'] if level else 1) if g['panel'] else bound
        unroll = window is not None and level == 1
        if unroll:
            length = 1
        emit(f'  for (int {var}=0; {var}<{length}; ++{var}) {{')
        if pipeline and level:
            emit('  ppl::enable_pipeline();')
        emit(f'  int {coord} = {formula};')
        order = g['engine_window']['sequence'] if unroll else ((0, i) for i in stores['issues'])
        for turn, idx in order:
            item = g['nodes'][idx]
            if item['outer'] != (level == 0):
                continue
            token = f'{idx}_{turn}' if unroll else str(idx)
            column = f'(n+{turn*w*b})' if unroll else 'n'
            v = f't{token}'
            dim, off = f'd{token}', f'o{token}'
            kind, dtype, rect = item['kind'], item['dtype'], item['rect']
            args = [values[0 if g['nodes'][r]['outer'] else turn, r] for r in item['args']]
            if item['engine'] == 'load':
                key = item['role'].lower()
                if key == 'scale':
                    size = [rect[1]-rect[0], 1, rect[3]-rect[2], 1]
                    base = [f'{column}/128+{rect[0]}', 0, rect[2], 0]
                elif key == 'bias':
                    size = [1, 1, 1, w]
                    base = [0, 0, 0, f'{column}+{rect[0]}']
                else:
                    size = [1, rect[1]-rect[0], 1, rect[3]-rect[2]]
                    base = [0, ('m' if key == 'x' else column)+f'+{rect[0]}', 0, rect[2]]
                vector(dim, size)
                vector(off, base)
                emit(f'  auto {v} = make_tensor<{types[key]}>({dim}, {dim});')
                emit(f'  dma::load({v}, g_{key}.sub_view({dim}, {off}));')
            elif kind in ('overwrite_nt', 'accumulate_nt'):
                update = kind == 'accumulate_nt'
                if update:
                    v = args[2]
                else:
                    emit(f'  auto {v} = make_tensor<fp32>(dst, dst);')
                emit(f'  tiu::fmm2({v}, {args[0]}, {args[1]}, false, true, false, false, '
                     f'{str(update).lower()}, DT_FP32);')
            elif kind == 'write':
                vector(off, [0, f'm+{rect[0]}', 0, f'{column}+{rect[2]}'])
                if merge > 1:
                    emit(f'  dma::store(g_y.sub_view(joined, {off}), {group_buffer});')
                else:
                    emit(f'  dma::store(g_y.sub_view(dst, {off}), {args[0]});')
            elif kind == 'assemble':
                if idx not in allocated:
                    raise ValueError('missing assembly destination')
            elif kind == 'broadcast':
                v = args[0]
            else:
                if kind in ('convert', 'dequant'):
                    vector(dim, [1, rect[1]-rect[0], 1, rect[3]-rect[2]])
                elif kind == 'broadcast_bias':
                    vector(dim, [1, 1, 1, w])
                else:
                    dim = 'dst'
                if kind == 'round' and merge > 1:
                    offset = stores['rotation'][idx]
                    if offset == 0:
                        group_buffer = f'bundle{token}'
                        emit(f'  auto {group_buffer} = make_tensor<{dtype}>(joined, joined);')
                    vector(off, [0, h*offset, 0, 0])
                    v = f'{group_buffer}.sub_view(dst, {off})'
                elif idx in destinations:
                    parent = destinations[idx]
                    target = parent['id']
                    if target not in allocated:
                        vector('panel'+str(target), [1, w, 1, step])
                        emit(f'  auto t{target} = make_tensor<bf16>(panel{target}, panel{target});')
                        allocated.add(target)
                    origin = parent['rect']
                    vector(off, [0, rect[0]-origin[0], 0, rect[2]-origin[2]])
                    v = f't{target}.sub_view({dim}, {off})'
                else:
                    emit(f'  auto {v} = make_tensor<{dtype}>({dim}, {dim});')
                if kind in ('convert', 'round', 'broadcast_bias'):
                    emit(f'  tiu::cast({v}, {args[0]}, RM_HALF_TO_EVEN);')
                elif kind == 'dequant' and mode == 'vector':
                    shape, scale = 'groups'+token, 'factors'+token
                    vector(shape, [w//128, 128, step//128, 128])
                    vector(scale, [w//128, 1, step//128, 1])
                    emit(f'  tiu::fmul({v}.view({shape}), {args[0]}.view({shape}), '
                         f'{args[1]}.view({scale}));')
                elif kind in ('dequant', 'add'):
                    fun = 'fmul' if kind == 'dequant' else 'fadd'
                    emit(f'  tiu::{fun}({v}, {args[0]}, {args[1]});')
                elif kind == 'silu':
                    emit(f'  auto gate{token} = make_tensor<fp32>(dst, dst);')
                    emit(f'  sigmoid_fp32(gate{token}, {args[0]}, &dst, &dst);')
                    emit(f'  tiu::fmul({v}, {args[0]}, gate{token});')
                else:
                    raise ValueError(kind)
            values[turn, idx] = v
    parts += ['  }', '  }', '}']
    return g, '\n'.join(parts)+'\n'


def row_scaling_family(op, shape, tile, cluster, *, keep, order, pipeline,
                       defer, assembly=None, cache="dequant", ranks=(1, 2, 4)):
    """Prepare full-output launches under a fixed, row-partitioned policy.

    The local working set must fit a whole output cluster on the smallest
    shard. Splitting K or silently changing reuse on smaller shards would
    invalidate the comparison. Shared points refer to the same lowering.
    This function only enumerates inputs to lower_panels.
    """
    m, n, k = shape
    require(tuple(ranks) == (1, 2, 4) and all(type(r) is int for r in ranks)
            and type(m) is int and m > 0 and m % ranks[-1] == 0, "row scaling")
    require(type(pipeline) is bool, "pipeline flag")
    points = {}
    for mode in ("strong", "weak"):
        for r in ranks:
            rows = m if mode == "strong" else m//ranks[-1]*r
            key = (r, rows)
            if key in points:
                points[key]["series"].append(mode)
                continue
            config = dict(op=op, shape=(rows,n,k), tile=tuple(tile), ranks=r, groups=r,
                          cluster=tuple(cluster), keep=keep, order=order, defer=defer,
                          assembly=assembly, cache=cache)
            graph = panel_graph(**config)
            require(len(graph["clusters"]) == r and all(graph["clusters"]),
                    "empty owner")
            points[key] = dict(series=[mode], options=dict(config, pipeline=pipeline))
    return list(points.values())
