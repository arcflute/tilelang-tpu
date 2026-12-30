# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Experimental native replay for transposed-weight finite NT pipelines."""
import re
from .rv_stream_plan import require
from .rv_stream_matrix import reductions, partition
from .rv_contracts import digest


def _panel_axes(m, n, h, w, axes, allow_fold):
    """Recover a constant column index only for an exact singleton domain."""
    if allow_fold and len(axes) == 1 and n == w:
        axes = [*axes, (1, 0)]
    require(len(axes) == 2 and axes[0][0]*h == m and axes[1][0]*w == n,
            'panel outer extents')
    return axes[0][1], axes[1][1]


def lower_nt(full, cores, strict, *, axis='m', choice=0, panels=None):
    """Validate the lowered source, then assign physical storage for a repeated tile."""
    from tvm import tir, ir, arith, transform
    from .phase import AssignTPUAddresses
    from .rv_shadow_storage import _problem
    from .rv_binary_comparison import _image
    gv, = full.functions
    f = full[gv]
    target = f.attrs['target']
    require(target.kind.name=='tpu' and str(target.attrs['mcpu'])=='bm1690e'
            and str(target.attrs['tpu-programming-model'])=='rv' and len(f.params)==3
            and bool(f.attrs['tir.noalias']) and type(cores) is int and cores in (1,2,4)
            and type(strict) is bool and axis in ('m','n'), 'NT domain')
    dim = 2048
    shape = tuple(map(int, f.buffer_map[f.params[0]].shape)) + (int(f.buffer_map[f.params[1]].shape[0]),)
    M, depth, N = shape
    if panels is None:
        require(shape == (dim, dim, dim), 'legacy NT shape')
    stmt, loops = f.body, []
    allow_fold = panels is not None and panels.get('binding') is not None
    for axis_index in range(2):
        if allow_fold and axis_index == 1 and isinstance(stmt, tir.Allocate):
            break
        require(isinstance(stmt,tir.For) and int(stmt.kind)==int(stmt.min)==0,'outer loops')
        loops.append(stmt)
        stmt=stmt.body
    locals_ = set()
    for _ in range(4):
        require(isinstance(stmt,tir.Allocate) and int(stmt.condition)==1, 'allocation')
        ptr=stmt.buffer_var
        require(ptr.type_annotation.storage_scope=='shared.dyn' and
                ptr.type_annotation.element_type.dtype==stmt.dtype,'pointer')
        alloc, stmt = stmt,stmt.body
        require(isinstance(stmt,tir.DeclBuffer) and stmt.buffer.data.same_as(ptr)
                and list(map(int,alloc.extents))==list(map(int,stmt.buffer.shape)), 'decl')
        locals_.add(stmt.buffer)
        stmt=stmt.body
    require(isinstance(stmt,tir.SeqStmt) and (len(stmt.seq) in (6,8) or (panels is not None and len(stmt.seq)==5)),'panel')
    a,b,c = stmt.seq[:3]
    d,e = stmt.seq[-2:]
    if len(stmt.seq)==5:
        body, iterations, t = [], 1, 0
    elif len(stmt.seq)==6:
        loop=stmt.seq[3]
        require(isinstance(loop,tir.For) and int(loop.min)==1 and int(loop.kind)==0
                and isinstance(loop.body,tir.SeqStmt) and len(loop.body.seq)==3,'K loop')
        body,iterations,t=loop.body.seq,int(loop.extent)+1,loop.loop_var
    else:
        # Constant simplification eliminated exactly one trip of the update loop.
        body,iterations,t=stmt.seq[3:6],2,1
    h,w,k = map(int,c.value.args[6:9])
    from .rv_stream_binding import direct_geometry
    wide = (panels is not None and panels.get('direct') is True
            and k == depth and direct_geometry(h, w, k, granularity=panels.get('granularity')))
    require((wide or (h in (64,128) and w in (64,128,256))) and k in (64,128,256,512,1024,2048)
            and k*iterations==depth,'panel shape')
    i, j = _panel_axes(M, N, h, w, [(int(a.extent), a.loop_var) for a in loops], allow_fold)
    dims = dict(X=[h,k],W=[w,k],Y=[h,w],x=[h,k],w=[w,k],a=[h,w],y=[h,w])
    analyzer, roles = arith.Analyzer(), {}
    def inspect(node, role, modes, offset):
        require(isinstance(node,tir.Evaluate) and node.value.op.name=='tir.call_extern','NT statement')
        op=node.value
        mm=role=='xwa'
        require(op.args[0].value==('tl.tpu.gemm' if mm else 'tl.tpu.copy')
                and len(op.args)==(10 if mm else 3),'NT op')
        if mm:
            require(list(map(int,op.args[4:]))==[0,1,h,w,k,int(modes[-1]=='3')],'K accumulator')
        for r,ch,mode in zip(op.args[1:],role,modes):
            require(r.op.name=='tl.region' and isinstance(r.args[0],tir.BufferLoad)
                    and list(map(int,r.args[1:]))==[int(mode),*dims[ch]],'access')
            view=r.args[0]
            buf=view.buffer
            require(buf.same_as(roles.setdefault(ch,buf)) and not buf.strides
                    and int(buf.elem_offset)==0 and len(view.indices)==2 and
                    str(buf.dtype)==('float32' if ch=='a' else 'float16'),'value')
            if ch.isupper():
                require(buf.same_as(f.buffer_map[f.params['XWY'.index(ch)]]) and
                        list(map(int,buf.shape))==dict(X=[M,depth],W=[N,depth],Y=[M,N])[ch] and buf.scope()=='global','operand')
            else:
                require(buf in locals_ and list(map(int,buf.shape))==dims[ch],'storage')
            idx={'X':[i*h,offset],'W':[j*w,offset],'Y':[i*h,j*w]}.get(ch,[0,0])
            for value,expect in zip(view.indices,idx):
                require(int(analyzer.simplify(value-expect))==0,'tile offset')
        return op
    nodes = []
    for p,seq in enumerate(((a,b,c),body)):
        for value,r,m in zip(seq,('Xx','Ww','xwa'),('12','12','113' if p else '112')):
            nodes.append(inspect(value,r,m,t*k if p else 0))
    nodes += [inspect(d,'ay','12',0),inspect(e,'yY','12',0)]
    require(len({r.data for r in roles.values()})==7,'alias')
    if panels is not None:
        from .rv_stream_panel_nt import materialize
        require(not strict and choice == 0 and axis == 'm', 'ambiguous panel policy')
        return materialize(full, nodes, roles, [M,N,depth], [h,w,k], cores, **panels)
    grid = partition(dim,dim,h,w,cores,cores if axis=='m' else 1)
    options = reductions([0,h,0,w],dim,k,strict)
    require(type(choice) is int and 0<=choice<len(options),'NT search rank')
    graph,path = options[choice]
    slots,seq = {},[]
    for v in path['order']:
        node=graph[v]
        q=v//3
        index=(v%3+3*int(q!=0)) if v<3*(dim//k) else 6+(v-3*(dim//k))
        op=nodes[index]
        names=('Xx','Ww','xwa','Xx','Ww','xwa','ay','yY')[index]
        args=list(op.args)
        for aa,ch in enumerate(names,1):
            r=op.args[aa]
            if ch.islower():
                key={'x':'X'+str(q%path['versions']),'w':'W'+str(q%path['versions']),
                     'a':'acc','y':'out'}[ch]
                if key not in slots:
                    dtype=roles[ch].dtype
                    ptr=tir.Var(key,ir.PointerType(ir.PrimType(dtype),'shared.dyn'))
                    slots[key]=tir.decl_buffer(dims[ch],dtype,name=key,data=ptr)
                buf,idx=slots[key],[0,0]
            else:
                buf=roles[ch]
                idx={'X':[i*h,q*k],'W':[j*w,q*k],'Y':[i*h,j*w]}[ch]
            args[aa]=tir.Call(r.dtype,r.op,[tir.BufferLoad(buf,idx),*r.args[1:]])
        seq.append(tir.Evaluate(tir.Call(op.dtype,op.op,args)))
    stmt=tir.SeqStmt(seq)
    for buf in reversed(list(slots.values())):
        stmt=tir.Allocate(buf.data,buf.dtype,buf.shape,tir.const(True,'bool'),tir.DeclBuffer(buf,stmt))
    for outer in reversed(loops):
        stmt=tir.For(outer.loop_var,outer.min,outer.extent,outer.kind,stmt)
    fn=f.with_body(stmt)
    for key in f.attrs.keys():
        if str(key).startswith('tilelang.tpu.lmem.'):
            fn=fn.without_attr(key)
    scheduled=ir.IRModule({gv:fn},attrs=full.attrs)
    with transform.PassContext(config={'tl.AddressAssignEmitProblem':True}):
        native=AssignTPUAddresses(scheduled,target)
        problem=_problem(native)
    addresses={name:int(native[gv].attrs['tilelang.tpu.lmem.address.'+name]) for name in slots}
    sizes={b['name']:b['size'] for b in problem['buffers']}
    require(set(slots)==set(sizes) and problem['bank_count']==16 and problem['bank_size']==16384,
            'NT target geometry')
    for name,buf in slots.items():
        nr,nc=map(int,buf.shape)
        require(sizes[name]==(nr//64)*nc*(4 if name=='acc' else 2),'NT physical lane')
    # The experiment requires exclusive storage even when the allocator can reuse.
    replay = []
    offset=0
    for buf in problem['buffers']:
        offset=(offset+problem['bank_size']-1)//problem['bank_size']*problem['bank_size']
        replay.append(offset)
        offset+=buf['size']
    require(offset<=problem['bank_count']*problem['bank_size'],'capacity')
    with transform.PassContext(config={'tl.AddressAssignEmitProblem':True,'tl.AddressAssignPolicy':'replay',
                                       'tl.AddressAssignReplayAddresses':','.join(map(str,replay))}):
        assigned=AssignTPUAddresses(scheduled,target)
    realized={b['name']:int(assigned[gv].attrs['tilelang.tpu.lmem.address.'+b['name']]) for b in problem['buffers']}
    require(_problem(assigned)==problem and list(realized.values())==replay,'native addresses')
    record=dict(version='rv-nt-v1',execution_allowed=False,source=digest(_image(full)),
                assigned=digest(_image(assigned)),geometry=[h,w,k],D=dim,cores=cores,axis=axis,
                owners=grid,graph=graph,path=path,initial=addresses,addresses=realized,
                problem=problem,options=[x[1]['cost'] for x in options],choice=choice)
    return record,assigned


def nt_grid(dim, geometry, cores, groups, walk):
    """A rank owns complete output rectangles and the full inner reduction."""
    h, w, k = geometry
    require(type(groups) is int and type(cores) is int and cores in (1, 2, 4) and
            0 < groups <= cores and cores % groups == 0 and
            walk in ('row', 'snake', 'column'), 'grid factors')
    require(dim % k == 0 and dim % (groups*h) == 0 and
            dim % (cores//groups*w) == 0, 'uniform rectangles')
    rows, cols = dim//(groups*h), dim//(cores//groups*w)
    grid = partition(dim, dim, h, w, cores, groups, 'column' if walk == 'column' else 'row')
    if walk == 'snake':
        for items in grid:
            for i in range(1, rows, 2):
                start = i*cols
                items[start:start+cols] = reversed(items[start:start+cols])
    return grid


def generate_grid_nt(full, entry, cores, *, groups, walk, choice=0):
    """Map independently allocated NT reductions to rectangular work-item regions."""
    require(re.fullmatch('[a-z][a-z0-9]{4,13}', entry), 'NT identity')
    plan, assigned = lower_nt(full, cores, False, choice=choice)
    plan['owners'] = nt_grid(plan['D'], plan['geometry'], cores, groups, walk)
    plan.update(groups=groups, walk=walk, axis='grid')
    return plan, assigned, {name:_emit(plan, entry, name) for name in ('board', 'model')}


def generate_nt(full, entry, cores, strict, *, axis='m', choice=0):
    """Emit guarded targets only after a fresh structural and native proof."""
    require(re.fullmatch('[a-z][a-z0-9]{4,13}',entry),'NT identity')
    plan, assigned = lower_nt(full,cores,strict,axis=axis,choice=choice)
    return plan,assigned,{name:_emit(plan,entry,name) for name in ('board','model')}


def probe_domain(plan, tiles, steps):
    """Isolated NT prefix. Zero K steps denotes a round-trip of X only."""
    h,w,k=plan['geometry']
    count=plan['D']**2//(h*w)
    require(plan['D']==2048 and plan['cores']==1 and plan['path']['strict']
            and (h,w,k)==(64,128,512) and type(steps) is int and steps in (0,1,2,4)
            and type(tiles) is int and tiles in (1,4,16,64,256)
            and (tiles==1 or steps==4) and tiles<count,'prefix domain')
    # A sparse rank-one traversal includes the final tile and row transitions.
    ids=[i*(count-1)//max(1,tiles-1) for i in range(tiles)]
    return dict(tiles=ids, k=steps*k, copy=not steps, stride=plan['D'])


def generate_probe(full, entry, tiles, steps):
    require(re.fullmatch('[a-z][a-z0-9]{4,13}',entry),'NT identity')
    record,assigned=lower_nt(full,1,True)
    record['diagnostic']=probe_domain(record,tiles,steps)
    return record,assigned,{name:_emit(record,entry,name) for name in ('board','model')}


def panel_nt(full, entry, cores, strict, *, axis='m', choice=0, columns=2):
    """Calibrate full reductions on independent column subsets of each rank."""
    require(re.fullmatch('[a-z][a-z0-9]{4,13}',entry), 'NT identity')
    record,assigned = lower_nt(full,cores,strict,axis=axis,choice=choice)
    require(type(columns) is int and columns in (1,2,4)
            and columns*record['geometry'][1]*(cores if axis=='n' else 1) <= record['D'],
            'calibration width')
    record['panel_columns'] = columns
    return record,assigned,{name:_emit(record,entry,name) for name in ('board','model')}


def _emit(plan,entry,domain):
    require(plan['version']=='rv-nt-v1' and plan['execution_allowed'] is False
            and domain in ('board','model'),'NT test only')
    h,w,k=plan['geometry']
    path,graph=plan['path'],plan['graph']
    pairs=reductions([0,h,0,w],plan['D'],k,path['strict'])
    require(pairs[plan['choice']]==(graph,path),'NT order')
    row,col=plan['D']//h,plan['D']//w
    cores=plan['cores']
    msplit=plan['axis']=='m'
    if plan['axis'] == 'grid':
        require(not any(k in plan for k in ('panel_columns', 'diagnostic')) and
                plan['owners'] == nt_grid(plan['D'], plan['geometry'], cores,
                                          plan['groups'], plan['walk']), 'rank grid')
    else:
        require(plan['axis'] in ('m', 'n'), 'NT axis')
        require(plan['owners']==partition(plan['D'],plan['D'],h,w,cores,cores if msplit else 1),
                'NT grid')
    lines = _preamble(entry, domain, cores)
    put = lines.append
    nr=row//cores if msplit else row
    nc=col if msplit else col//cores
    if 'panel_columns' in plan:
        limit = plan['panel_columns']
        require(type(limit) is int and limit in (1,2,4) and limit <= nc
                and 'diagnostic' not in plan, 'reduction panel')
        # Preserve full strides between ranks and an independent complete K.
        put('  {')
        put(f'    for (unsigned j=0; j<{limit}; ++j) {{')
        put(f'      const unsigned m=r*{nr*h if msplit else 0};')
        put(f'      const unsigned n=(j+r*{0 if msplit else nc})*{w};')
    probe=plan.get('diagnostic')
    if probe:
        tiles=len(probe['tiles'])
        require(probe==probe_domain(plan,tiles,probe['k']//k),'stale diagnostic')
        put(f'  for (unsigned it=0; it<{tiles}; ++it) {{')
        put(f'    unsigned flat=it*{row*col-1}/{max(tiles-1,1)};')
        put(f'    unsigned m=flat/{col}*{h}, n=flat%{col}*{w};')
        put('    {')
    elif plan['axis'] == 'grid':
        columns = cores//plan['groups']
        nr, nc = row//plan['groups'], col//columns
        loops = [('i', nr), ('j', nc)]
        if plan['walk'] == 'column':
            loops.reverse()
        for depth, (idx, size) in enumerate(loops, 1):
            put('  '*depth + f'for (unsigned {idx}=0; {idx}<{size}; ++{idx}) {{')
        offset = f'((i&1)?{nc}-1-j:j)' if plan['walk'] == 'snake' else 'j'
        put(f'      const unsigned m=(i+(r/{columns})*{nr})*{h};')
        put(f'      const unsigned n=({offset}+(r%{columns})*{nc})*{w};')
    elif 'panel_columns' not in plan:
        put(f'  for (unsigned i=0; i<{nr}; ++i) {{')
        put(f'    for (unsigned j=0; j<{nc}; ++j) {{')
        put(f'      const unsigned m=(i+r*{nr if msplit else 0})*{h};')
        put(f'      const unsigned n=(j+r*{0 if msplit else nc})*{w};')
    regs={}
    def define(key):
        if key in regs:
            return regs[key]
        r=8+len(regs)
        require(r<32,'tensor field limit')
        regs[key]=r
        a=plan['addresses'][key]
        t=32 if key=='acc' else 16
        size=(w,k) if key.startswith('W') else (h,k) if key.startswith('X') else (h,w)
        put(f'      RVT_CFGTR({r},0,TEEW_E{t},0,HW_ALIGN_LAYOUT,{a});')
        put(f'      RVT_CFGTR_SHAPE({r},1,{size[0]},1,{size[1]});')
        return r
    def global_view(r,base,stride,count,length):
        put(f'      RVT_CFGGR({r},0,TEEW_E16,0,FREE_LAYOUT,{base});')
        put(f'      RVT_CFGGR_SHAPE({r},1,{count},1,{length});')
        put(f'      RVT_GR_STRIDE({r},FREE_LAYOUT,{stride*stride},{stride},{stride},1);')
    if probe and probe['copy']:
        tr=define('out')
        for g,base,inst in [(32,'x',f'rvt_dma_ld({tr},32)'),(34,'y',f'rvt_dma_st(34,{tr})')]:
            global_view(g,base+'+2*(m*2048+n)',2048,h,w)
            put(f'      {inst};')
            put('      rvt_sync_i(0xdeadbeef, 0);')
        order=[]
    elif probe:
        order=path['order'][:3*(probe['k']//k)]+path['order'][-2:]
    else:
        order=path['order']
    for v in order:
        node=graph[v]
        unit=node['engine']
        op=node['kind']
        source=[define(name) for name in node['inputs']]
        if unit!='store':
            dst=define(node['slot'])
        if unit=='load':
            name,ix,num,reg=('x','m',h,32) if op=='activation' else ('b','n',w,33)
            start=node['range'][2]
            global_view(reg,f'{name}+2*({ix}*2048+{start})',2048,num,k)
            put(f'      rvt_dma_ld({dst},{reg});')
        elif unit=='matrix':
            cmd='rvt_fmm2a_nt' if op=='accumulate_nt' else 'rvt_fmm2_nt'
            put('      rvt_cfg_quant(0);')
            put('      rvt_cfg_satu(0, false);')
            put(f'      {cmd}({dst},{source[0]},{source[1]},0,0,0);')
        elif unit=='store':
            global_view(34,'y+2*(m*2048+n)',2048,h,w)
            put(f'      rvt_dma_st(34,{source[0]});')
        else:
            require(op=='round','epilogue')
            put('      rvt_cfg_satu(0, true);')
            put('      rvt_cfg_round_mode(0);')
            put(f'      rvt_cvt_f2f({dst},{source[0]});')
        if path['strict'] or unit=='store':
            put('      rvt_sync_i(0xdeadbeef, 0);')
    put('    }\n  }\n}')
    return '\n'.join(lines + _wrapper(entry))+'\n'


def _preamble(entry, domain, cores, *, guard_single=False):
    require(domain in ('model', 'board'), 'NT target')
    gate = ('!defined(USING_CMODEL) || !defined(__x86_64__) || !defined(kernel_EXPORTS) || '
            'defined(libkernel_EXPORTS) || defined(USING_PCIE)' if domain=='model' else
            '!defined(__riscv) || __riscv_xlen != 64 || !defined(libkernel_EXPORTS) || '
            'defined(USING_CMODEL) || defined(kernel_EXPORTS)')
    lines=[]
    put=lines.append
    put('#if !defined(TILELANG_RV_STREAM_TEST_V1) || !defined(TILELANG_RV_NT_TEST) || '
        '!defined(TILELANG_TPU_RV) || !defined(__tpub_7_1_e__) || !defined(__bm1690e__) || '
        '!defined(__sg2260e__) || defined(TILELANG_TPU_TPUKERNEL) || '
        'defined(TILELANG_RV_PCIE_PAIR_V1) || defined(TILELANG_RV_LATE_MODEL_TEST) || '+gate)
    put('#error RV_NT_TEST_ONLY\n#endif')
    put('static const char purpose[] __attribute__((used, section(".tilelang.rv.binary"))) = '
        f'"rv-nt-v1:{domain}:mm:{entry}";')
    put('#include "ppl_helper.h"\n#include "atomic_def.h"\n#include "rvt_api.h"')
    put(f'void {entry}_inner(global_addr_t x, global_addr_t b, global_addr_t y) {{')
    put('  rvt_cfg_lanemask(gdma_get_lane_mask());')
    if cores > 1 or guard_single:
        put('  unsigned r=tpu_workitem_index();')
        put(f'  if (r>={cores} || tpu_workitem_num()!={cores}) return;')
    else:
        put('  const unsigned r=0;')
    return lines


def _wrapper(entry):
    lines = []
    put = lines.append
    put('typedef struct { global_addr_t x, w, y; } nt_args;')
    put(f'int {entry}(const void * args) {{')
    put('  const nt_args *p = (const nt_args *)args;\n  rvt_kernel_start();')
    put(f'  {entry}_inner(p->x,p->w,p->y);')
    put('  rvt_sync_i(0xdeadbeef, 0);\n  return 0;\n}')
    put(f'TPUKERNEL_FUNC_REGISTER({entry})')
    return lines
