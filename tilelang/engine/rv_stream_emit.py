# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Explicit RV study exporter. There is no builder, runner or JIT registration."""
import re
from .rv_stream_plan import resources, offsets, verify, require, barriers


def _loop(groups, ids, starts, periods, fences):
    """Find an affine repeated subtrace, proving each instance against its origins."""
    signatures = [tuple((x%4, *ids(x)) for x in g) for g in groups]
    flat = [[starts[x//4] for x in g] for g in groups]
    best = (0, 0, 1, 1, 0)
    for step in range(1, min(len(groups)//2, 32)+1):
        if step % periods:
            continue
        for i in range(min(24,len(groups)-step)):
            delta = flat[i+step][0]-flat[i][0]
            if delta <= 0:
                continue
            j = i+step
            while (j < len(groups) and signatures[j] == signatures[j-step] and
                   (j in fences) == (j-step in fences) and
                   all(x-y == delta for x,y in zip(flat[j],flat[j-step]))):
                j += 1
            n = (j-i)//step
            if n > 1 and (n-1)*step > best[0]:
                best = ((n-1)*step, i, step, n, delta)
    return best[1:]


def emit(record, entry, domain, *, sync, reuse, parallel=False, unroll=1, compact=False, diagnostic=None,
         calibration_tiles=None):
    """Generate a single-core binary test source for a checked assignment.

    The experiment assumes normal RV address dependencies and independent
    configuration fields. No capability is inferred for the default provider.
    """
    p, w, cols = record['plan'], record['width'], record['cols']
    op, addr = record['op'], record['addresses']
    require(re.fullmatch('[a-z][a-z0-9]{4,15}',entry)
            and op in ('add','sub','mul') and domain in ('model','board')
            and record['execution_allowed'] is False, 'offline identity')
    require(sync in ('wave','window','local','exit') and reuse in ('full','partial','fixed')
            and type(parallel) is bool and type(unroll) is int and 1 <= unroll <= 8, 'policy')
    edges, _ = verify(p)
    if 'scaling' in record:
        from .rv_stream_scaling import check_scaling
        require(calibration_tiles is None and diagnostic in (None, 'minimal', 'read_write', 'two_reads'),
                'full scaling domain')
        starts = check_scaling(record)
    else:
        starts = offsets(record['rows'],cols,w)
    require(record['edges'] == edges and starts == record['starts'] and
            len(starts) == p['count'], 'graph binding')
    values = sorted(addr.values())
    hierarchical = record.get('regions',{}).get('version')=='rv-hierarchy-v2'
    require(hierarchical or len(values) == sum(p['versions']) and all(type(x) is int and x%64 == 0
            and 0 <= x <= 262144-2*w for x in values)
            and all(b-a >= 2*w for a,b in zip(values, values[1:])), 'slot alias')
    def ids(task):
        return resources(task,p['versions'],p['window'])
    groups = p['groups']
    fence = barriers(p, sync)
    require(type(compact) is bool and (not compact or cols == w), 'contiguous rows')
    fixed = reuse == 'fixed'
    tr = {}
    for dma in [False,True]:
        for key in sorted(addr):
            tr[dma,key] = 8+len(tr) if fixed else 8+3*int(dma)+'ABC'.index(key[0])
    require(max(tr.values()) < 32, 'TR range')
    gr = dict(A=32,B=33,C=34)
    lines = []
    put = lines.append
    gate = ('!defined(kernel_EXPORTS) || !defined(USING_CMODEL) || !defined(__x86_64__) || '
            'defined(USING_PCIE) || defined(libkernel_EXPORTS)' if domain == 'model' else
            '!defined(libkernel_EXPORTS) || !defined(__riscv) || __riscv_xlen != 64 || '
            'defined(kernel_EXPORTS) || defined(USING_CMODEL)')
    put('#if !defined(TILELANG_RV_STREAM_TEST_V1) || !defined(TILELANG_TPU_RV) || '
        '!defined(__tpub_7_1_e__) || !defined(__bm1690e__) || !defined(__sg2260e__) || '
        'defined(TILELANG_RV_OBJECT_ONLY) || defined(TILELANG_TPU_TPUKERNEL) || '
        'defined(TILELANG_RV_PCIE_PAIR_V1) || defined(TILELANG_RV_LATE_MODEL_TEST) || '+gate)
    put('#error RV_STREAM_TEST_ONLY\n#endif')
    put('static const char purpose[] __attribute__((used, section(".tilelang.rv.binary"))) = '
        f'"rv-stream-v1:{domain}:G:{op}:{entry}";')
    put('#include "ppl_helper.h"\n#include "atomic_def.h"\n#include "rvt_api.h"')
    put(f'void {entry}_inner(global_addr_t a,global_addr_t b,global_addr_t c) {{')
    put('  rvt_cfg_lanemask(gdma_get_lane_mask());')

    def config(r,local,dma,expr,fields):
        family = 'TR' if local else 'GR'
        layout = 'FREE_LAYOUT' if dma else 'HW_ALIGN_LAYOUT'
        if compact and dma:
            layout = 'HW_ALIGN_LAYOUT' if local else 'CONTINUOUS_LAYOUT'
        if 'base' in fields:
            put(f'  RVT_CFG{family}({r},0,TEEW_E16,0,{layout},{expr});')
        if 'shape' in fields:
            put(f'  RVT_CFG{family}_SHAPE({r},1,64,1,{w});')
        if dma and not compact and 'stride' in fields:
            n, step = (w,w) if local else (64*cols,cols)
            put(f'  RVT_{family}_STRIDE({r},FREE_LAYOUT,{n},{step},{step},1);')

    all_fields = {'stride','shape','base'}
    dynamic = all_fields if reuse == 'full' else {'base'}
    rounding = '  rvt_cfg_satu(0, false);\n  rvt_cfg_round_mode(0);'
    if diagnostic is None and reuse != 'full' and 'regions' not in record:
        # Distinct descriptor roles are never clobbered by another field user.
        # Partial writes keep shape and stride while replacing the base.
        initialized = set()
        for (dma,key),r in tr.items():
            if r not in initialized:
                config(r,True,dma,addr[key],all_fields if fixed else all_fields-dynamic)
                initialized.add(r)
        for r in gr.values():
            config(r,False,True,None,all_fields-dynamic)
        put(rounding)
    def wave(j,delta=0):
        if parallel:
            put('  rvt_parallel(1);')
        for task in groups[j]:
            k, keys = task%4, ids(task)
            dma = k != 2
            regs = [tr[dma,key] for key in keys]
            if not fixed:
                for key,r in zip(keys,regs):
                    config(r,True,dma,addr[key],dynamic)
            if dma:
                role = keys[0][0]
                g = gr[role]
                pointer = f'{role.lower()} + {starts[task//4]}'
                if delta:
                    pointer += f' + (global_addr_t)step*{delta}'
                config(g,False,True,pointer,dynamic)
                put(f'  rvt_dma_ld({regs[0]}, {g});' if k < 2 else
                    f'  rvt_dma_st({g}, {regs[0]});')
            else:
                if reuse == 'full':
                    put(rounding)
                put(f'  rvt_f{op}({regs[2]}, {regs[0]}, {regs[1]});')
        if parallel:
            put('  rvt_parallel(0);')
        if j in fence:
            put('  rvt_sync_i(0xdeadbeef, 0);')
    fragments = None
    require(calibration_tiles is None or hierarchical, 'calibration needs a hierarchy')
    if hierarchical and diagnostic is not None:
        from .rv_stream_diagnostic import rank_traffic
        require('scaling' in record and not parallel and not compact and sync == 'exit'
                and fixed and unroll == 1, 'traffic mode')
        fragments = rank_traffic(record, diagnostic, put)
        start, period, reps, delta = fragments['loop']
    elif hierarchical:
        from .rv_stream_hierarchy import emit_domain
        require(diagnostic is None and not parallel and not compact and sync=='exit'
                and fixed and unroll==1, 'hierarchical policy')
        fragments = emit_domain(record, put, calibration_tiles=calibration_tiles)
        start, period, reps, delta = fragments['loop']
    elif diagnostic is not None:
        from .rv_stream_diagnostic import traffic
        require(not parallel and not compact and not fence and 'regions' not in record
                and reuse == 'fixed', 'control isolation')
        traffic(record, diagnostic, put)
        start, period, reps, delta = 0, 1, 1, 0
    elif 'regions' in record:
        from .rv_stream_regions import emit_regions
        require(reuse == 'fixed' and not compact and unroll == 1, 'split policy')
        fragments = emit_regions(record, put, parallel, fence)
        start, period, reps, delta = fragments['loop']
    else:
        start, period, reps, delta = _loop(groups,ids,starts,unroll,fence)
        end = start+period*reps
        if any((j in fence) != ((start+(j-start)%period) in fence) for j in range(start,end)):
            start,period,reps,delta,end = 0,1,1,0,1
        for j in range(start):
            wave(j)
        if reps > 1:
            put(f'  for (int step=0; step<{reps}; ++step) {{')
        for j in range(start,start+period):
            wave(j,delta)
        if reps > 1:
            put('  }')
        for j in range(end,len(groups)):
            wave(j)
    put('}\ntypedef struct { global_addr_t a,b,c; } stream_args;')
    put(f'int {entry}(const void * args) {{')
    put('  const stream_args *p = (const stream_args *)args;')
    put('  rvt_kernel_start();')
    put(f'  {entry}_inner(p->a,p->b,p->c);')
    put('  rvt_sync_i(0xdeadbeef, 0);\n  return 0;\n}')
    put(f'TPUKERNEL_FUNC_REGISTER({entry})')
    trace = dict(loop=[start,period,reps,delta],fences=sorted(fence),
        tr={('dma' if d else 'math')+s:v for (d,s),v in tr.items()},gr=gr,
        hazards=edges,assumptions=['normal address dependencies','no asynchronous CFG clobber',
                                  'descriptor uses captured or ordered before reconfiguration'])
    if fragments:
        trace.update(fragments)
    return '\n'.join(lines)+'\n', trace
