# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Opt-in NT lowering with explicit addresses and whole-output ownership."""
import re
from copy import deepcopy
from .rv_stream_plan import require
from .rv_stream_panels import panel_graph, output_leases
from .rv_contracts import digest


def materialize(full, ops, roles, shape, tile, cores, *, groups, cluster=(1, 1), keep='X',
                order='row', prefix=None, layout=0, defer=False, slots_out=1, merge=1, wave=None, ahead=0,
                n_pipeline=None, weight_layout='compact', binding=None, direct=False, cache='dequant', k_after=None,
                granularity=None):
    from tvm import tir, ir, transform
    from .phase import AssignTPUAddresses
    from .rv_shadow_storage import _problem
    from .rv_binary_comparison import _image
    require(cache == 'dequant' or
            (cache == 'reload' and binding == dict(local=0, tr=0, gr=0)
             and n_pipeline and wave == merge == cluster[0]),
            'reload requires independent TRs and one immutable GR per wave')
    plan = panel_graph('gemm', shape, tile, cores, groups, cluster=cluster, keep=keep,
                       order=order, prefix=prefix, defer=defer, direct=direct, cache=cache,
                       granularity=granularity)
    require(order in ('row', 'column') and type(layout) is int and layout in (0, 1, 2), 'layout')
    if wave is not None:
        from .rv_stream_waves import arrange
        arrange(plan, wave, ahead)
    else:
        require(type(ahead) is int and ahead == 0, 'missing wave')
    if k_after is not None:
        from .rv_stream_engine import reduction_window
        require(n_pipeline is None and slots_out == merge == cluster[0], 'joined K window')
        plan['k_window'] = reduction_window(plan, k_after)
        plan['order'] = plan['k_window']['order']
    lease = output_leases(plan, slots_out, merge)
    if granularity is not None:
        require(n_pipeline and binding and direct and wave in (1, 2, 4, 8)
                and slots_out == merge and wave % merge == 0 and cluster[0] % wave == 0,
                'bound full-K wave must close each rectangle')
    if slots_out > 1 or granularity is not None:
        plan['output_leases'] = lease
    policy = None
    if n_pipeline is not None:
        from .rv_stream_iterations import schedule_iterations, iteration_events, slot
        require(wave is not None and (granularity is not None or
                                     slots_out == merge == wave and merge > 1)
                and layout == 2 and type(n_pipeline) is dict, 'N pipeline rectangle')
        plan['n_pipeline'] = policy = schedule_iterations(plan, **n_pipeline)
        if 'tail_window' in policy:
            require(binding == dict(local=1, tr=1, gr=1), 'carry requires independent W resources')
        for rank in range(cores):
            iteration_events(plan, rank, policy)
    require(weight_layout in ('compact', 'separate_bank'), 'weight placement policy')
    if weight_layout == 'separate_bank':
        require(policy and policy['versions'] == 2 and plan['loops'][1] > 1,
                'independent bank requires a physical second weight')
        plan['weight_layout'] = weight_layout
    if direct:
        require(policy and binding and (granularity is not None or merge == 4),
                'direct NT requires a bound rectangle')
        plan['direct'] = True
    if binding is not None:
        from .rv_stream_binding import validate
        validate(binding, policy)
        plan['binding'] = dict(binding)
    gv, = full.functions
    fn = full[gv]
    target = fn.attrs['target']
    i, j = tir.Var('i', 'int32'), tir.Var('j', 'int32')
    h, w, k = tile
    a, b = cluster
    cols = cores // groups
    rows, width = plan['loops']
    # The allocation IR spans every rank. Each rank executes the indicated subset.
    slots, refs = {}, {}
    code = [[], []]
    proto = dict(activation=(0, 'Xx'), weight=(1, 'Ww'), overwrite_nt=(2, 'xwa'),
                 accumulate_nt=(5, 'xwa'), round=(-2, 'ay'), write=(-1, 'yY'))
    pattern = policy['sequence'] if policy else [(0, t) for t in lease['issues']]
    for turn, idx in pattern:
        node = plan['nodes'][idx]
        idx0, names = proto[node['kind']]
        ref = ops[idx0]
        mode = node['role']
        box = node['rect']
        args = list(ref.args)
        # Use the consuming iteration, not the last weight issued.
        if policy:
            inputs = [slot(plan, plan['nodes'][v], turn, policy['versions'])[0]
                      for v in node['args']]
            key = slot(plan, node, turn, policy['versions'])[0]
        else:
            inputs = [refs[v] for v in node['args']]
            if mode == 'acc':
                key = f'acc{box[0]//h}_{box[2]//w}'
                require(not inputs[2:] or inputs[2:] == [key], 'accumulator lease')
            elif mode in ('X', 'W'):
                key = mode + str(idx)
            elif mode == 'output':
                key = 'out' if slots_out == 1 or merge > 1 else 'out'+str(lease['rotation'][idx])
            else:
                key = 'Y'
            refs[idx] = key
        node.setdefault('slot', key)
        for z, ch in enumerate(names, 1):
            region = ref.args[z]
            if ch.isupper():
                buf = roles[ch]
                yy = i*(a*h)+box[0]
                column = j*width+turn if policy else j
                xx = column*(b*w)+box[0]
                offsets = dict(X=[yy, box[2]], W=[xx, box[2]], Y=[yy, column*(b*w)+box[2]])
                pos = offsets[ch]
            else:
                name = key if z == len(names) else inputs[z-1]
                spec = roles[ch]
                if name not in slots:
                    ptr = tir.Var(name, ir.PointerType(ir.PrimType(spec.dtype), 'shared.dyn'))
                    extent = (h*merge, w) if name.startswith('out') else spec.shape
                    slots[name] = tir.decl_buffer(extent, spec.dtype, name=name, data=ptr)
                buf, pos = slots[name], [0, 0]
                if name.startswith('out') and mode == 'output' and merge > 1:
                    pos = [h*lease['rotation'][idx], 0]
            sizes = list(region.args[1:])
            if mode == 'Y' and merge > 1:
                sizes[1] = tir.const(h*merge, 'int32')
            args[z] = tir.Call(region.dtype, region.op, [tir.BufferLoad(buf, pos), *sizes])
        code[int(not node['outer'])].append(tir.Evaluate(tir.Call(ref.dtype, ref.op, args)))
    loops = [(i, rows*groups), (j, cols if policy else width*cols)]
    if order == 'column':
        loops.reverse()
    (u, nu), (v, nv) = loops
    inner = tir.For(v, 0, nv, 0, tir.SeqStmt(code[1]))
    body = tir.For(u, 0, nu, 0, tir.SeqStmt(code[0]+[inner]))
    for buf in reversed(list(slots.values())):
        body = tir.Allocate(buf.data, buf.dtype, buf.shape, tir.const(True, 'bool'), tir.DeclBuffer(buf, body))
    fn = fn.with_body(body)
    for key in fn.attrs.keys():
        if str(key).startswith('tilelang.tpu.lmem.'):
            fn = fn.without_attr(key)
    scheduled = ir.IRModule({gv: fn}, attrs=full.attrs)
    with transform.PassContext(config={'tl.AddressAssignEmitProblem': True}):
        initial = AssignTPUAddresses(scheduled, target)
    problem = _problem(initial)
    buffers = problem['buffers']
    require(len(buffers) <= 24 and {x['name'] for x in buffers} == set(slots), 'descriptor capacity')
    bank = problem['bank_size']
    capacity = bank*problem['bank_count']
    tail, addr = 0, {}
    # A whole-bank placement is useful for isolation but may exhaust the
    # descriptor-address space for a large resident rectangle. The packed
    # policy still reserves every logical slot through its last reader.
    alignment = problem['alignment'] if layout == 2 else bank
    require(alignment >= 64 and bank % alignment == 0, 'native alignment')
    placement = sorted(buffers, key=lambda buf: -buf['size']) if layout == 2 else (
        buffers if layout == 0 else reversed(buffers))
    if policy:
        # Preserve the original slots for a placement-only control.
        extras = [slot(plan, n, 0, 1)[0] for n in plan['nodes']
                  if n['kind'] == 'weight' and n['id'] != policy['weight']]
        placement.sort(key=lambda buf: '_v' in buf['name'] or buf['name'] in extras)
        if 'tail_window' in policy:
            placement.sort(key=lambda buf: buf['name'].startswith('W') and '_v' in buf['name'])
    for item in placement:
        name = item['name']
        height, extent = map(int, slots[name].shape)
        require(item['size'] == height//64*extent*(4 if name.startswith('acc') else 2), 'stride')
        # Extra versions are placed last, after all invariant and temporary
        # ranges. Round the start, not the reserved byte count, to a bank.
        extra = policy and name.startswith('W') and '_v' in name
        boundary = bank if extra and weight_layout == 'separate_bank' else alignment
        tail = (tail+boundary-1)//boundary*boundary
        addr[name] = tail
        tail += item['size']
    # A fixed second position leaves the original range empty. There
    # is no fictitious value, DMA or consumer at the unused location.
    if binding and binding['local'] == 2:
        key, = [name for name in addr if name.startswith('W')]
        size = next(b['size'] for b in buffers if b['name'] == key)
        plan['vacant'] = [addr[key], addr[key]+size]
        addr[key] = (tail+alignment-1)//alignment*alignment
        tail = addr[key]+size
    require(tail <= capacity, 'physical storage')
    values = ','.join(str(addr[x['name']]) for x in buffers)
    config = {'tl.AddressAssignEmitProblem': True, 'tl.AddressAssignPolicy': 'replay',
              'tl.AddressAssignReplayAddresses': values}
    with transform.PassContext(config=config):
        native = AssignTPUAddresses(scheduled, target)
    require(_problem(native) == problem and all(
        int(native[gv].attrs['tilelang.tpu.lmem.address.'+key]) == addr[key]
        for key in addr), 'native placement changed')
    plan.update(addresses=addr, layout=layout, problem=problem, tail=tail,
                reserved=sum(item['size'] for item in buffers), source=digest(_image(full)),
                scheduled=digest(_image(scheduled)), assigned=digest(_image(native)))
    return plan, native


def generate(full, entry, cores, **policy):
    from .rv_stream_nt import lower_nt
    require(re.fullmatch('[a-z][a-z0-9]{4,13}', entry), 'NT entry')
    plan, assigned = lower_nt(full, cores, False, panels=policy)
    if 'n_pipeline' not in plan:
        return plan, assigned, {d: _source(plan, entry, d) for d in ('model', 'board')}
    from .rv_stream_iterations import bind_descriptors, iteration_events
    sources, epochs = {}, {}
    for domain in ('model', 'board'):
        epochs[domain] = []
        sources[domain] = _source(plan, entry, domain, epochs[domain])
    require(epochs['model'] == epochs['board'], 'target descriptor drift')
    plan['descriptor_epoch'] = epochs['board']
    for rank in range(cores):
        events = iteration_events(plan, rank, plan['n_pipeline'])
        bound = bind_descriptors(events, plan['descriptor_epoch'])
        if 'binding' in plan:
            from .rv_stream_binding import trace
            trace(plan, bound)
    return plan, assigned, sources


def repartition_assigned(plan, assigned_image, groups, entry, *, expected_plan):
    """Change the launch grid of an already allocated, whole-domain NT plan.

    materialize constructs global loop extents before slicing them by rank.
    Reuse an independently pinned assignment only when every allocation,
    per-cluster instruction and global loop extent stays identical. This
    experiment cannot authorize execution or change output lifetimes.
    """
    require(isinstance(assigned_image, str) and digest(plan) == expected_plan
            and plan['assigned'] == digest(assigned_image), 'allocation identity')
    require(plan['op'] == 'gemm' and plan['execution_allowed'] is False
            and 'waves' not in plan and plan['panel'] is None and type(groups) is int
            and re.fullmatch('[a-z][a-z0-9]{4,13}', entry), 'full NT experiment')

    def rebuild(grid_rows):
        return panel_graph('gemm', plan['shape'], plan['tile'], plan['cores'], grid_rows,
                           cluster=plan['cluster'], keep=plan['keep'], order=plan['walk'],
                           defer=plan['defer'])

    domain = {'groups', 'clusters', 'owners', 'rank_grid', 'loops'}
    old, new = rebuild(plan['groups']), rebuild(groups)
    for key, value in old.items():
        actual = plan[key]
        if key == 'nodes':
            actual = [{k: v for k, v in node.items() if k != 'slot'} for node in actual]
        require(digest(actual) == digest(value), 'parent schedule')
        if key not in domain:
            require(digest(value) == digest(new[key]), 'local schedule changed')
    for axis in (0, 1):
        require(old['loops'][axis] * old['rank_grid'][axis]
                == new['loops'][axis] * new['rank_grid'][axis], 'allocation loop extent')
    if 'output_leases' in plan:
        q = plan['output_leases']
        require(digest(q) == digest(output_leases(new, q['slots'], q['merge'])),
                'changed release order')
    child = deepcopy(plan)
    child.update({key: new[key] for key in domain})
    child['parent'] = expected_plan
    return child, {d: _source(child, entry, d) for d in ('model', 'board')}


def _source(plan, entry, domain, epoch=None):
    from .rv_stream_nt import _preamble, _wrapper
    lines = _preamble(entry, domain, plan['cores'])
    put = lines.append
    h, w, step = plan['tile']
    height, width, depth = plan['shape']
    x, y = plan['cluster']
    groups, cols = plan['rank_grid']
    rows, columns = plan['loops']
    axes = [('i', rows, 'm', f'(i+(r/{cols})*{rows})*{x*h}'),
            ('j', columns, 'n', f'(j+(r%{cols})*{columns})*{y*w}')]
    if plan['walk'] == 'column':
        axes.reverse()
    lease = plan.get('output_leases', dict(merge=1, issues=plan['order']))
    merge = lease['merge']
    regs = {}
    policy = plan.get('n_pipeline')
    if policy:
        from .rv_stream_iterations import slot
        axes[1] = ('j', 1, 'n', axes[1][-1])
    pattern = policy['sequence'] if policy else [(0, t) for t in lease['issues']]

    def tensor(idx, turn=0):
        n = plan['nodes'][idx]
        if policy and (n['kind'] == 'weight' or 'tail_window' in policy and n['role'] == 'acc'):
            return slot(plan, n, turn, policy['versions'])[0]
        key = n['slot']
        if merge > 1 and n['kind'] == 'round':
            return key+'_'+str(lease['rotation'][idx])
        return key
    # Allocate stable register numbers before moving any producer.
    extra = [n['id'] for n in plan['nodes'] if policy and n['kind'] == 'weight'
             and n['id'] != policy['weight']]
    for idx in [i for i in lease['issues'] if i not in extra] + extra:
        key = tensor(idx)
        if key != 'Y':
            regs.setdefault(key, 8+len(regs))
    for turn, idx in pattern:
        key = tensor(idx, turn)
        if key != 'Y':
            regs.setdefault(key, 8+len(regs))
    require(max(regs.values()) < (31 if merge > 1 else 32), 'tensor descriptor limit')
    binding = plan.get('binding')
    if binding:
        from .rv_stream_binding import choice
        first = tensor(policy['weight'])
        resources = (regs[first], 1+max(r for k, r in regs.items() if '_v' not in k))
        require(not binding['tr'] or resources[1] < 31, 'no alternate tensor descriptor')

    def register(idx, turn):
        if binding and idx == policy['weight']:
            return resources[choice(binding['tr'], turn)]
        return regs[tensor(idx, turn)]

    configured = set()
    for level, (var, bound, coord, expr) in enumerate(axes):
        limit = (plan['panel'] if level else 1) if plan['panel'] else bound
        put(f'  for (unsigned {var}=0; {var}<{limit}; ++{var}) {{')
        put(f'    const unsigned {coord}={expr};')
        for turn, idx in pattern:
            node = plan['nodes'][idx]
            if node['outer'] != (level == 0):
                continue
            defines = []
            key = tensor(idx, turn)
            typ = node['kind']
            a, _, b, *_ = node['rect']
            if policy and typ in ('weight', 'write'):
                if typ == 'weight':
                    a += turn*y*w
                else:
                    b += turn*y*w
            if key != 'Y' and (turn, key) not in configured:
                configured.add((turn, key))
                tr = register(idx, turn)
                defines.append(tr)
                bits = 32 if key.startswith('acc') else 16
                nr, nc = (w, step) if key[0] == 'W' else (h, step) if key[0] == 'X' else (h, w)
                address = plan['addresses'][key if typ == 'weight' or node['role'] == 'acc' else node['slot']]
                if merge > 1 and typ == 'round':
                    address += lease['rotation'][idx]*(h//64)*w*2
                put(f'    RVT_CFGTR({tr},0,TEEW_E{bits},0,HW_ALIGN_LAYOUT,{address});')
                put(f'    RVT_CFGTR_SHAPE({tr},1,{nr},1,{nc});')
            src = [register(v, turn) for v in node['args']]
            if node['engine'] in ('load', 'store'):
                if typ == 'write':
                    if merge > 1:
                        base = plan['addresses']['out']
                        put(f'    RVT_CFGTR(31,0,TEEW_E16,0,HW_ALIGN_LAYOUT,{base});')
                        put(f'    RVT_CFGTR_SHAPE(31,1,{h*merge},1,{w});')
                        src = [31]
                        defines.append(31)
                    g, p, nr, nc, stride = 34, f'y+2*((m+{a})*{width}+n+{b})', h*merge, w, width
                elif typ == 'activation':
                    g, p, nr, nc, stride = 32, f'x+2*((m+{a})*{depth}+{b})', h, step, depth
                else:
                    g, p, nr, nc, stride = 33, f'b+2*((n+{a})*{depth}+{b})', w, step, depth
                    if binding:
                        g += 2*choice(binding['gr'], turn)
                    elif idx == plan.get('k_window', {}).get('second'):
                        g = 35
                    elif policy and turn % policy['versions']:
                        g = 35
                # Replicas read exactly the same immutable GR definition.
                # Each DMA has a distinct local destination and TR.
                if idx not in extra:
                    defines.append(g)
                total = (width if typ == 'weight' else height)*stride
                if idx not in extra:
                    put(f'    RVT_CFGGR({g},0,TEEW_E16,0,FREE_LAYOUT,{p});')
                    put(f'    RVT_CFGGR_SHAPE({g},1,{nr},1,{nc});')
                    put(f'    RVT_GR_STRIDE({g},FREE_LAYOUT,{total},{stride},{stride},1);')
                if typ == 'write':
                    put(f'    rvt_dma_st({g},{src[0]});')
                    put('    rvt_sync_i(0xdeadbeef, 0);')
                else:
                    put(f'    rvt_dma_ld({register(idx, turn)},{g});')
            elif node['engine'] == 'matrix':
                insn = 'rvt_fmm2_nt' if typ == 'overwrite_nt' else 'rvt_fmm2a_nt'
                put('    rvt_cfg_quant(0);')
                put('    rvt_cfg_satu(0, false);')
                put(f'    {insn}({regs[key]},{src[0]},{src[1]},0,0,0);')
            else:
                require(typ == 'round', 'NT epilogue')
                put('    rvt_cfg_satu(0, true);')
                put('    rvt_cfg_round_mode(0);')
                put(f'    rvt_cvt_f2f({regs[key]},{src[0]});')
            if epoch is not None:
                if node['engine'] == 'store':
                    uses = src + [g]
                elif node['engine'] == 'load':
                    uses = [g, register(idx, turn)]
                else:
                    uses = src + [regs[key]]
                epoch.append(dict(point=[turn, idx], defines=defines, uses=uses))
    put('  }\n  }\n}')
    return '\n'.join(lines+_wrapper(entry))+'\n'
