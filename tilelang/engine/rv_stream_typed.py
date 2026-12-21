# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Typed four-operand experimental lowering and guarded host contract.

This output goes to the PPL frontend for native allocation. A successful
compile is insufficient for admission. The consumer must recover the
scheduled program, including epilogue and resource ownership, after LTO.
"""
import re
import struct
from .rv_stream_plan import require
from .rv_stream_matrix import partition, tile_graph, schedule_tile


def operands(op, m, n, k):
    require(op in ('bias_silu', 'w8a16') and all(type(i) is int and 0 < i <= 8192
                                               for i in (m, n, k)), 'four operand domain')
    quant = op == 'w8a16'
    io = 'bf16' if quant else 'fp16'
    aux = ('scale', 'bf16', ((n+127)//128, (k+127)//128)) if quant else ('bias', 'fp16', (n,))
    result = []
    for role, dtype, shape in [('x', io, (m,k)), ('w', 'fp8e4m3' if quant else io, (n,k)),
                               aux, ('y', io, (m,n))]:
        size = 1 if dtype == 'fp8e4m3' else 2
        for extent in shape:
            size *= extent
        result.append(dict(name=role, dtype=dtype, shape=list(shape), size=size,
                           offset=8*len(result), access='write' if role == 'y' else 'read'))
    return result


def packet(op, shape, bases):
    fields = operands(op, *shape)
    require(len(bases) == len(fields), 'pointer count')
    ranges = []
    for item, base in zip(fields, bases):
        require(type(base) is int and base > 0 and base % 128 == 0, 'byte address')
        end = base + item['size'] + 256
        require(end <= 1 << 48 and all(end <= p or base >= q for p,q in ranges), 'frame')
        ranges.append((base, end))
    return struct.pack('<4Q', *(x+128 for x in bases))


def verify_frames(op, shape, bases, abi, inputs, output, observed):
    fields = operands(op, *shape)
    require(len(observed) == 4 and len(inputs) == 3 and type(abi) is bytes and
            packet(op, shape, bases) == abi, 'packet')
    for j, (field, x, frame) in enumerate(zip(fields, [*inputs, output], observed)):
        require(type(x) is bytes and type(frame) is bytes and
                len(frame) == field['size']+256 and len(x) == field['size'], 'length')
        require(frame[:128] == bytes([37+j])*128 and frame[-128:] == bytes([241-j])*128,
                'protection')
        require(frame[128:-128] == x, 'changed input or incorrect output')
    sentinel = 0x7fc0 if op == 'w8a16' else 0x7e00
    require(all(w != sentinel for w, in struct.iter_unpack('<H',output)), 'sentinel')


def program(op, name, ranks, tile, *, split='m', enable=True, pipeline=None, groups=None,
            traversal='row', panel=None):
    """Fully enumerate a bounded K region. Resolve SSA before the external compiler."""
    require(re.fullmatch('[a-z][a-z0-9]{3,12}',name) and split in ('m','n') and
            type(ranks) is int and ranks in (1,2,4) and type(enable) is bool,'program identity')
    dim = 2048
    h,w,step = tile
    require(h in (64,128) and w == 128 and step in (64,128,512,1024), 'tile')
    params = operands(op,dim,dim,dim)
    if groups is None:
        groups = ranks if split=='m' else 1
    if pipeline is None:
        pipeline = enable
    require(type(pipeline) is bool and traversal in ('row','column','snake'), 'backend policy')
    grid = partition(dim,dim,h,w,ranks,groups,'column' if traversal=='column' else 'row')
    require((dim//h)%groups==0 and (dim//w)%(ranks//groups)==0, 'grid tiling')
    quant = op == 'w8a16'
    graph = tile_graph(op,[0,h,0,w],dim,step,versions=2 if enable else 1)
    sched = schedule_tile(graph,share=True,serial=not enable)
    order = [i for i,_,_ in sched]
    require(sorted(order)==list(range(len(graph))) and all(order.index(j)<order.index(i)
            for i in order for j,_ in graph[i]['edges']), 'topological schedule')
    lines = ['#include "ppl.h"']
    if not quant:
        lines.append('#include "ppl_wrapper_func.h"')
    sig = ', '.join(p['dtype']+'* '+p['name'] for p in params)
    lines.extend(['using namespace ppl;',f'__KERNEL__ void {name}({sig}) {{'])
    emit = lines.append
    emit(f'  ppl::set_core_num({ranks});')
    emit('  int rank = ppl::get_core_index();')
    emit(f'  if (rank >= {ranks}) return;')
    dims = {'x':[1,dim,1,dim], 'w':[1,dim,1,dim], 'y':[1,dim,1,dim],
            'scale':[16,1,16,1], 'bias':[1,1,1,dim]}
    def vector(key, data):
        emit('  dim4 '+key+' = {'+', '.join(map(str,data))+'};')
    for p in params:
        key=p['name']
        vector('global_'+key,dims[key])
        emit(f"  auto g_{key} = gtensor<{p['dtype']}>(global_{key}, GLOBAL, {key});")
    mr = dim//h//groups
    nr = dim//w//(ranks//groups)
    if traversal=='snake':
        for row in grid:
            for i in range(1,mr,2):
                row[i*nr:(i+1)*nr] = reversed(row[i*nr:(i+1)*nr])
    nrow, ncol = mr, nr
    if panel is not None:
        require(type(panel) is int and panel in (1,2,4) and panel<=nr, 'panel columns')
        nrow,ncol = 1,panel
        grid = [[item for item in row if item[0]==row[0][0]][:panel] for row in grid]
    loops = [('u',nrow),('v',ncol)]
    for var,length in (loops[::-1] if traversal=='column' else loops):
        emit(f'  for (int {var}=0; {var}<{length}; ++{var}) {{')
    if pipeline:
        emit('  ppl::enable_pipeline();')
    cols = ranks//groups
    offset = f'((u%2==0)?v:({nr}-1-v))' if traversal=='snake' else 'v'
    emit(f'  int m = (u+(rank/{cols})*{mr})*{h};')
    emit(f'  int n = ({offset}+(rank%{cols})*{nr})*{w};')
    vector('outshape',[1,h,1,w])
    vector('outoffset',[0,'m',0,'n'])
    emit('  auto accum = make_tensor<fp32>(outshape, outshape);')
    values = {}
    for i in order:
        node = graph[i]
        kind, key, box = node['kind'], node['slot'], node['range']
        args = [values[j] for j in node['inputs']]
        out = 'v'+str(i)
        spec, off = 'd'+str(i), 'o'+str(i)
        if kind in ('activation','weight','scale','bias'):
            field = dict(activation='x', weight='w', scale='scale', bias='bias')[kind]
            info = next(p for p in params if p['name']==field)
            if kind in ('weight','activation'):
                vector(spec,[1,box[1]-box[0],1,box[3]-box[2]])
                vector(off,[0,'n' if kind=='weight' else 'm',0,box[2]])
            elif kind=='scale':
                vector(spec,[1,1,1,1])
                vector(off,['n/128',0,box[2],0])
            else:
                vector(spec,[1,1,1,w])
                vector(off,[0,0,0,'n'])
            emit(f"  auto {out} = make_tensor<{info['dtype']}>({spec}, {spec});")
            emit(f'  dma::load({out}, g_{field}.sub_view({spec}, {off}));')
        elif kind in ('broadcast','write'):
            if kind=='write':
                emit(f'  dma::store(g_y.sub_view(outshape, outoffset), {args[0]});')
            out=args[0]
        elif kind in ('overwrite_nt','accumulate_nt'):
            update='true' if kind=='accumulate_nt' else 'false'
            emit(f'  tiu::fmm2(accum, {args[0]}, {args[1]}, false, true, false, false, {update}, DT_FP32);')
            out='accum'
        else:
            dtype = node['dtype']
            shape = 'outshape'
            if kind in ('convert','dequant','broadcast_bias'):
                vector(spec,[1,1,1,w] if kind=='broadcast_bias' else [1,w,1,step])
                shape=spec
            emit(f'  auto {out} = make_tensor<{dtype}>({shape}, {shape});')
            if kind in ('convert','round','broadcast_bias'):
                emit(f'  tiu::cast({out}, {args[0]}, RM_HALF_TO_EVEN);')
            elif kind in ('add','dequant'):
                op_name='fadd' if kind=='add' else 'fmul'
                emit(f'  tiu::{op_name}({out}, {args[0]}, {args[1]});')
            elif kind=='silu':
                emit('  auto gate = make_tensor<fp32>(outshape, outshape);')
                emit(f'  sigmoid_fp32(gate, {args[0]}, &outshape, &outshape);')
                emit(f'  tiu::fmul({out}, {args[0]}, gate);')
            else:
                raise ValueError('unsupported stage')
        values[key]=out
    lines.extend(['  }','  }','}'])
    return dict(version='rv-typed-panel-v1',op=op,entry=name,cores=ranks,shape=[dim]*3,
                tile=tile,axis=split,groups=groups,traversal=traversal,panel=panel,
                pipeline=pipeline,scheduled=enable,owners=grid,schedule=sched,nodes=graph,
                abi=params,execution_allowed=False), '\n'.join(lines)+'\n'


def serialize_typed_calls(plan, source):
    """Add completion to the strict control after target intrinsic selection.

    This pass only accepts unpipelined test functions. The consumer must
    additionally validate the reachable lowered calls, including both paths
    through the overwrite/accumulate test and the last store.
    """
    require(plan['version'] == 'rv-typed-panel-v1' and plan['execution_allowed'] is False
            and not plan['scheduled'] and not plan['pipeline']
            and not plan.get('requested_local_fences'), 'strict control only')
    entry = plan['entry']
    require(re.fullmatch('[a-z][a-z0-9]{3,12}', entry), 'identifier')
    tail = 'int ' + entry + '_entry(const void * args)'
    require(source.count(tail) == 1 and 'rvt_parallel' not in source, 'entry')
    body, wrapper = source.split(tail)
    require(entry + '_inner(' in body and wrapper.count('rvt_sync_i(') == 1, 'wrapper')
    issues = set(('dma_ld dma_st fmm2_nt fmm2a_nt cvt_f2f cvt_f2i lane_bc smem_bc '
                  'fadd fsub fmul fmax fdiv sfu_taylor min max add cp').split())
    updates = {'cfg_quant', 'cfg_lanemask', 'cfg_round_mode', 'cfg_rsqrt_iter', 'cfg_satu'}
    emit, names = [], []
    for line in body.splitlines(keepends=True):
        emit.append(line)
        if 'rvt_' not in line.split('//')[0] or line.strip() == '#include "rvt_api.h"':
            continue
        call = re.fullmatch(r'(\s*)rvt_(\w+)\([^;]*\);\s*(?://.*)?', line.rstrip())
        require(call is not None and line.count('rvt_') == 1, 'unclassified call')
        op = call[2]
        require(op in issues or op in updates, 'unclassified opcode')
        if op in issues:
            emit.append(call[1] + 'rvt_sync_i(0xdeadbeef, 0);\n')
            names.append(op)
    require(names.count('dma_st') == 1 and names[-1] == 'dma_st' and
            names.count('fmm2_nt') == names.count('fmm2a_nt') ==
            plan['shape'][2] // plan['tile'][2], 'reduction sites')
    return ''.join(emit) + tail + wrapper, names
