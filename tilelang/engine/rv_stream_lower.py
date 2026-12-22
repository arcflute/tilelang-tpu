# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Bind RV stream plans to actual lowered tile regions and native bank assignment."""
from .rv_stream_plan import require, offsets, verify, place, resources
from .rv_binary_comparison import _image
from .rv_contracts import digest


def assign(full, target, rows, cols, width, op, plan, colour=0, *, layout=None, subdivision=None, pieces=2, fragment=None, hierarchy=None, scaling=None):
    import tvm
    from tvm import tir, ir, arith
    from .phase import AssignTPUAddresses
    from .rv_shadow_storage import _problem

    if scaling is None:
        starts = offsets(rows, cols, width)
    else:
        from .rv_stream_scaling import scaling_domain, check_scaling
        require(hierarchy is not None and not (fragment or subdivision or layout),
                "fixed hierarchy required")
        study = scaling_domain(rows, cols, width, hierarchy["cores"], scaling)
        starts = study["starts"]
    edges, peak = verify(plan)
    require(plan['count'] == len(starts) and op in ('add', 'sub', 'mul'), 'operator extent')
    gv, = full.functions
    f = full[gv]
    require(len(f.params) == 3 and bool(f.attrs['tir.noalias']) and
            ir.structural_equal(f.attrs['target'], target) and
            target.kind.name == 'tpu' and str(target.attrs['mcpu']) == 'bm1690e' and
            str(target.attrs['tpu-programming-model']) == 'rv', 'RV no-alias ABI')
    stmt = f.body
    loop = []
    for extent in (rows//64, cols//width):
        if extent == 1 and not isinstance(stmt, tir.For):
            loop.append(0)
        else:
            require(isinstance(stmt, tir.For) and int(stmt.extent) == extent and
                    int(stmt.min) == int(stmt.kind) == 0, 'serial loop')
            loop.append(stmt.loop_var)
            stmt = stmt.body
    locals_ = set()
    for _ in range(3):
        require(isinstance(stmt, tir.Allocate) and int(stmt.condition) == 1 and
                str(stmt.dtype) == 'float16' and list(map(int, stmt.extents)) == [64,width],
                'allocation')
        var, stmt = stmt.buffer_var, stmt.body
        require(isinstance(stmt, tir.DeclBuffer) and stmt.buffer.data.same_as(var)
                and var.type_annotation.storage_scope == 'shared.dyn'
                and str(var.type_annotation.element_type.dtype) == 'float16', 'pointer')
        locals_.add(stmt.buffer)
        stmt = stmt.body
    require(isinstance(stmt, tir.SeqStmt) and len(stmt.seq) == 4 and
            all(isinstance(s, tir.Evaluate) for s in stmt.seq), 'tile sequence')
    seq = [s.value for s in stmt.seq]
    roles, analyzer = {}, arith.Analyzer()
    for node, kind, names, modes in zip(seq, ('copy','copy',op,'copy'),
                                        ('Ax','By','zxy','zC'), ('12','12','211','12')):
        require(node.op.name == 'tir.call_extern' and node.args[0].value == 'tl.tpu.'+kind
                and len(node.args) == len(names)+1, 'binary data flow')
        for reg,name,mode in zip(node.args[1:], names, modes):
            require(reg.op.name == 'tl.region' and isinstance(reg.args[0], tir.BufferLoad)
                    and list(map(int,reg.args[1:])) == [int(mode),64,width], 'region')
            view = reg.args[0]
            b, glob = view.buffer, name.isupper()
            require(b.same_as(roles.setdefault(name,b)) and b.dtype == 'float16'
                    and not b.strides and int(b.elem_offset) == 0 and len(view.indices) == 2
                    and list(map(int,b.shape)) == ([rows,cols] if glob else [64,width])
                    and b.scope() == ('global' if glob else 'shared.dyn'), 'layout')
            require(f.buffer_map[f.params['ABC'.index(name)]].same_as(b) if glob
                    else b in locals_, 'operand')
            for got,want in zip(view.indices, (loop[0]*64,loop[1]*width) if glob else (0,0)):
                require(int(analyzer.simplify(got-want)) == 0, 'affine origin')
    require(len({x.data for x in roles.values()}) == 6, 'alias')
    # Materialize the full linear schedule once, outside the bounded search.
    slots, body = {}, []
    regions = None
    if hierarchy is not None:
        from .rv_stream_hierarchy import prepare, views, choices
        require(fragment is None and subdivision is None and layout is None, 'separate experiments')
        regions = prepare(rows,cols,width,hierarchy)
        by_tile = {k:i for row in regions['ownership']['tiles'] for i,k in enumerate(row)}
    elif fragment is not None:
        from .rv_stream_fragments import propose
        require(layout is None and subdivision is None and width == cols
                and fragment.get('version') == 1 and type(fragment['version']) is int,
                'standalone fragment experiment')
        # First replay on real allocations, including a provisional fragmented
        # order when making the second order search layout-sensitive.
        prior = dict(fragment, order='search') if fragment['order']=='refine' else None
        base, _ = assign(full, target, rows, cols, width, op, plan, colour,
                         layout=None if prior else 'best', fragment=prior)
        initial = base['layout']['baseline'] if prior else base['addresses']
        regions, chosen, decision = propose(plan, width, base['problem'], initial, fragment)
        if prior:
            require(chosen == base['addresses'], 'provisional replay drift')
        decision['native_input'] = dict(addresses=base['addresses'], assigned=base['assigned'],
                                        source=base['source'], tail=base['tail'])
    elif subdivision is not None:
        from .rv_stream_regions import partition
        regions = partition(plan, width, subdivision, pieces)
    waves = regions['waves'] if regions else [[[t, 0, width] for t in g] for g in plan['groups']]
    for wave in waves:
        for task, column, extent_part in wave:
            i,k = divmod(task,4)
            node = seq[k]
            local = dict(zip(('x','y','xyz','z')[k],
                             resources(task,plan['versions'],plan['window'])))
            if hierarchy is not None:
                local = dict(zip(('x','y','xyz','z')[k],views(regions,4*by_tile[i]+k,column,width)))
            args = [node.args[0]]
            for reg,name in zip(node.args[1:], ('Ax','By','zxy','zC')[k]):
                b = roles[name]
                if name.islower():
                    key, off, size = local[name] if hierarchy is not None else (local[name],column,width)
                    if key not in slots:
                        var = tir.Var(key, ir.PointerType(ir.PrimType(b.dtype),b.scope()))
                        slots[key] = tir.decl_buffer([64,size],b.dtype,name=key,data=var)
                    b, indices = slots[key], [0,off]
                else:
                    indices = list(divmod(starts[i]//2,cols))
                    indices[1] += column
                extents = list(reg.args[1:])
                if extent_part != width:
                    extents[-1] = tir.IntImm(extents[-1].dtype, extent_part)
                args.append(tir.Call(reg.dtype,reg.op,[tir.BufferLoad(b,indices),*extents]))
            span = ir.Span(ir.SourceName('rv-stream-'+str(task)),1,1,1,1)
            body.append(tir.Evaluate(tir.Call(node.dtype,node.op,args,span)))
    stmt = tir.SeqStmt(body)
    for b in reversed(list(slots.values())):
        stmt = tir.Allocate(b.data,b.dtype,b.shape,tir.const(True,'bool'),tir.DeclBuffer(b,stmt))
    fn = f.with_body(stmt)
    for key in f.attrs.keys():
        if str(key).startswith('tilelang.tpu.lmem.'):
            fn = fn.without_attr(key)
    scheduled = ir.IRModule({gv:fn},attrs=full.attrs)
    with tvm.transform.PassContext(config={'tl.AddressAssignEmitProblem':True}):
        problem = _problem(AssignTPUAddresses(scheduled,target))
    require(problem['buffer_count'] == len(slots) and (hierarchy is not None or len(slots)==sum(plan['versions'])) and
            problem['bank_count'] == 16 and problem['bank_size'] == 16384 and
            all(x['size'] == 2*int(slots[x['name']].shape[1]) for x in problem['buffers']), 'lane geometry')
    if hierarchy is not None:
        from .rv_stream_timeline import order_layouts
        layouts = choices(problem,regions,width)
        decision = order_layouts(layouts,regions,width,problem)
        addresses = layouts[decision['chosen']]
    else:
        addresses = place(problem,plan['groups'],plan['versions'],plan['window'],colour)
    if fragment is not None:
        from .rv_stream_layout import valid
        require(valid(problem, chosen), 'physical validation')
        addresses = chosen
    elif layout is not None:
        from .rv_stream_layout import select
        addresses, decision = select(problem, plan, addresses, layout)
    replay = [addresses[x['name']] for x in problem['buffers']]
    with tvm.transform.PassContext(config={'tl.AddressAssignEmitProblem':True,
                                          'tl.AddressAssignPolicy':'replay',
                                          'tl.AddressAssignReplayAddresses':','.join(map(str,replay))}):
        assigned = AssignTPUAddresses(scheduled,target)
    require(_problem(assigned) == problem and all(
        int(assigned[gv].attrs['tilelang.tpu.lmem.address.'+k]) == v
        for k,v in addresses.items()), 'native replay')
    record = dict(op=op,rows=rows,cols=cols,width=width,starts=starts,plan=plan,
                  addresses=addresses,problem=problem,edges=edges,
                  peak=max(len({s for task in wave for s in resources(task,plan['versions'],
                            plan['window'])}) for wave in plan['groups'])*2*width,
                  live_after_wave=peak*2*width,reserved=len(slots)*2*width,
                  tail=max(addresses.values())+2*width,source=digest(_image(full)),
                  assigned=digest(_image(assigned)),execution_allowed=False)
    if hierarchy is not None:
        sizes = {x['name']:x['size'] for x in problem['buffers']}
        record.update(reserved=sum(sizes.values()),tail=max(a+sizes[k] for k,a in addresses.items()),
                      layout=decision,peak=decision['peak'],live_after_wave=0)
    if fragment is not None:
        record['peak'] = regions['peak']
        record['live_after_wave'] = 0
    if layout is not None or fragment is not None:
        record["layout"] = decision
    if regions is not None:
        record["regions"] = regions
    if scaling is not None:
        record["scaling"] = study
        check_scaling(record)
    return record,assigned


def generate(module, target, operation, shape, width, entry, *, expanded=True,
             window=None, priority='WCAB', versions=None, depth=None, colour=0,
             sync='wave', reuse='full', parallel=False, compact=False, unroll=1):
    """Opt-in test exit. No caller-provided addresses or task IDs are accepted.

    The shape is the actual view seen by lowering. A zero-copy reinterpretation
    of an entire dense FP16 tensor must be checked at the call boundary.
    """
    from .rv_stream_plan import schedule
    from .rv_stream_emit import emit

    rows, cols = shape
    count = len(offsets(rows, cols, width))
    plan = schedule(count, count if window is None else window, expanded,
                    priority, versions, depth)
    record, assigned = assign(module, target, rows, cols, width, operation, plan, colour)
    results = {}
    for domain in ('model', 'board'):
        text, commands = emit(record, entry, domain, sync=sync, parallel=parallel,
                              reuse=reuse, unroll=unroll, compact=compact)
        results[domain] = dict(source=text, commands=commands)
    return record, assigned, results


def generate_fragments_v1(module, target, operation, shape, width, entry, options):
    """Explicit test-only fragment lowering, requiring native problem extraction."""
    from .rv_stream_plan import schedule
    from .rv_stream_emit import emit
    rows, cols = shape
    count = len(offsets(rows, cols, width))
    plan = schedule(count, count, True, 'WCAB', [2,2,2], 2)
    record, mod = assign(module, target, rows, cols, width, operation, plan, fragment=options)
    products = {}
    for domain in ('model','board'):
        text, commands = emit(record, entry, domain, sync='exit', reuse='fixed')
        products[domain] = dict(source=text, commands=commands)
    return record, mod, products


def joint(full, target, rows, cols, width, op, plan, policy):
    """Reschedule on verified allocations only. Keep every feasible incumbent."""
    from .rv_stream_hierarchy import prepare
    from .rv_stream_timeline import order_layouts
    require(not policy['strict'] and not policy['probe'] and policy['layout']=='best',
            'joint domain')
    if policy['version'] == 3:
        from .rv_stream_frontier import explore
        return explore(policy, rows, cols, width,
                       lambda proposal: assign(full,target,rows,cols,width,op,plan,hierarchy=proposal))
    candidates = [dict(policy,method=m) for m in ('critical','modulo','adaptive')]
    history, closed, scores = [], set(), []
    current = dict(policy)
    for step in range(3):
        record, mod = assign(full,target,rows,cols,width,op,plan,hierarchy=current)
        addr, actual = record['addresses'], record['layout']
        events = record['regions']['events']
        point = digest([events,addr])
        def value(layout):
            a,b = [item['total'] for item in layout['scenarios']]
            return a+b+max(a,b)+layout['scores'][layout['chosen']]
        evaluated = []
        for proposal in candidates:
            h = prepare(rows,cols,width,proposal)
            cost = order_layouts([addr],h,width,record['problem'])
            evaluated.append([value(cost),proposal['method'],digest(h['events'])])
        history.append(dict(native=record['assigned'],addresses=addr,events=events,
                            policy=current,rerank=sorted(evaluated),actual=value(actual),
                            rank=actual['ranked'].index(actual['chosen']),tail=record['tail']))
        scores.append((value(actual),record['tail'],step,record,mod))
        if point in closed:
            break
        closed.add(point)
        alternatives = [x for x in evaluated if x[1]!=current['method'] and x[2]!=digest(events)]
        current = dict(policy,method=min(alternatives or evaluated)[1])
    _,_,step,record,mod = min(scores)
    record['joint'] = dict(history=history,chosen=step,tie='tail then iteration',
                           stop='cycle' if len(history)>len(closed) else 'BOUNDED',
                           input_policy=policy)
    return record,mod
