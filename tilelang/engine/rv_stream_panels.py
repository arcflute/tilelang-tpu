# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Finite output clusters for the experimental RV lowering.

A template describes one rank's rectangular cluster. Outer-loop invariants
survive the inner loop. A lease is local to the rank and the input epoch.
External tensors have distinct bases and are dense. Neither this graph nor
a predicted completion permits changing the backend's synchronization.
"""
from collections import Counter
from itertools import product

from .rv_stream_matrix import partition
from .rv_stream_plan import require


def panel_graph(op, shape, tile, ranks, groups, *, cluster=(1, 1), keep='none',
                cache='dequant', prefix=None, order='row', defer=False, assembly=None,
                direct=False, granularity=None):
    """Generate SSA with explicit multi-consumer input and accumulator versions."""
    m, n, depth = shape
    h, w, step = tile
    a, b = cluster
    require(op in ('gemm', 'bias', 'bias_silu', 'w8a16') and
            all(type(v) is int and 0 < v <= 8192 for v in (*shape, *tile, a, b, groups, ranks))
            and ranks in (1, 2, 4) and ranks % groups == 0, 'panel domain')
    require(granularity is None or type(granularity) is int and granularity == 1,
            'unknown granularity contract')
    typed = (granularity is not None and op != 'gemm' and
             h in (64, 128, 256, 512) and w in (128, 256, 512) and step in (1024, 2048))
    quant = op == 'w8a16'
    grouped = assembly is not None
    if grouped:
        require(quant and assembly in ('strips', 'vector') and step >= 128 and
                step % 128 == w % 128 == 0 and
                (cache == 'dequant' or (assembly == 'vector' and cache == 'reload'
                                         and keep != 'W')),
                'dense group assembly')
    from .rv_stream_binding import direct_geometry
    require(type(direct) is bool and (not direct or
            (op == 'gemm' and step == depth and direct_geometry(h, w, step, granularity=granularity))),
            'unsupported direct NT')
    require((typed or direct or (h in (64, 128) and w in (64, 128, 256))) and
            step in (64, 128, 256, 512, 1024, 2048) and depth % step == 0
            and (not quant or grouped or (w == 128 and 128 % step == 0 and depth % 128 == 0)),
            'tile or group boundary')
    cols = ranks // groups
    require(m % (h*a*groups) == n % (w*b*cols) == 0 and a*b <= 8, 'incomplete cluster')
    require(keep in ('X', 'W', 'none') and cache in ('raw', 'dequant', 'reload') and
            order in ('row', 'column', 'snake') and type(defer) is bool, 'loop policy')
    require(keep == 'none' or (keep == 'X' and order == 'row') or
            (keep == 'W' and order == 'column'), 'residency outside invariant axis')
    outer = partition(m, n, h*a, w*b, ranks, groups, 'column' if order == 'column' else 'row')
    rows = m // (groups*h*a)
    width = n // (cols*w*b)
    if order == 'snake':
        for grid in outer:
            for i in range(1, rows, 2):
                grid[i*width:(i+1)*width] = reversed(grid[i*width:(i+1)*width])
    if prefix is not None:
        require(type(prefix) is int and 0 < prefix <= (rows if order == 'column' else width),
                'prefix domain')
        outer = [grid[:prefix] for grid in outer]
    data_type = 'bf16' if quant else 'fp16'
    boxes = list(product(range(a), range(b)))
    owners = [[[i+x*h, i+(x+1)*h, j+y*w, j+(y+1)*w]
               for i, _, j, _ in grid for x, y in boxes] for grid in outer]
    events, lookup, chains = [], {}, {}

    def emit(kind, role, rect, dtype, unit, args=(), persistent=False, unique=False):
        # Base and offset are relative to a rank's outer and inner induction variables.
        key = (role, tuple(rect), dtype, tuple(args), kind, persistent)
        if not unique and key in lookup:
            return lookup[key]
        idx = len(events)
        for j in args:
            events[j]['users'].append(idx)
            require(not persistent or events[j]['outer'], 'escaping temporary')
        events.append(dict(id=idx, kind=kind, role=role, rect=list(rect), dtype=dtype,
                           engine=unit, args=list(args), users=[], outer=persistent,
                           space='global' if kind == 'write' else 'local'))
        lookup[key] = idx
        return idx

    def product_inputs(x, y, k):
        xr = [x*h, (x+1)*h, k, k+step]
        wr = [y*w, (y+1)*w, k, k+step]
        ix = emit('activation', 'X', xr, data_type, 'load', persistent=keep == 'X')
        if grouped:
            # One accumulator update can depend on many disjoint rounded pieces.
            pin = keep == 'W'
            slices = []
            for u in range(wr[0], wr[1], 128):
                for t in range(k, k+step, 128):
                    slices.append([u, u+128, t, t+128])
            if assembly == 'vector':
                # Re-read both members of the quantized pair together. New
                # producer ids also give the conversion a distinct generation.
                repeat = cache == 'reload'
                raw = emit('weight', 'W', wr, 'e4m3fn', 'load', persistent=pin, unique=repeat)
                sg = [wr[0]//128, wr[1]//128, k//128, (k+step)//128]
                scales = emit('scale', 'scale', sg, 'bf16', 'load', persistent=pin, unique=repeat)
                cast = emit('convert', 'converted', wr, 'bf16', 'vector', [raw], pin)
                factor = emit('broadcast', 'scale_view', wr, 'bf16', 'view', [scales], pin)
                iw = emit('dequant', 'scaled', wr, 'bf16', 'vector', [cast, factor], pin)
            else:
                pieces = []
                for u, v, t, end in slices:
                    sub = [u, v, t, end]
                    raw = emit('weight', 'W', sub, 'e4m3fn', 'load', persistent=pin)
                    sg = [u//128, u//128+1, t//128, t//128+1]
                    scales = emit('scale', 'scale', sg, 'bf16', 'load', persistent=pin)
                    cast = emit('convert', 'converted', sub, 'bf16', 'vector', [raw], pin)
                    factor = emit('broadcast', 'scale_view', sub, 'bf16', 'view', [scales], pin)
                    pieces.append(emit('dequant', 'piece', sub, 'bf16', 'vector',
                                       [cast, factor], pin))
                iw = emit('assemble', 'scaled', wr, 'bf16', 'view', pieces, pin)
            events[iw]['groups'] = [[i, j, i//128, j//128] for i, _, j, _ in slices]
            return ix, iw
        iw = emit('weight', 'W', wr, 'e4m3fn' if quant else data_type, 'load',
                  persistent=keep == 'W', unique=cache == 'reload')
        if quant:
            group = [y*w//128, y*w//128+1, k//128, k//128+1]
            s = emit('scale', 'scale', group, 'bf16', 'load', persistent=keep == 'W')
            pin = keep == 'W' and cache == 'dequant'
            force = cache != 'dequant'
            raw = emit('convert', 'converted', wr, 'bf16', 'vector', [iw], pin, force)
            gain = emit('broadcast', 'scale_view', wr, 'bf16', 'view', [s], pin)
            iw = emit('dequant', 'scaled', wr, 'bf16', 'vector', [raw, gain], pin, force)
        return ix, iw

    def finish(x, y, rect):
        value = chains[x, y]
        if op in ('bias_silu', 'bias'):
            bias = emit('bias', 'bias', rect[2:], 'fp16', 'load', persistent=keep == 'W')
            ext = emit('broadcast_bias', 'bias32', rect[2:], 'fp32', 'vector',
                       [bias], keep == 'W')
            value = emit('add', 'post', rect, 'fp32', 'vector', [value, ext])
            if op == 'bias_silu':
                value = emit('silu', 'activation32', rect, 'fp32', 'vector', [value])
        rounded = emit('round', 'output', rect, data_type, 'vector', [value])
        emit('write', 'Y', rect, data_type, 'store', [rounded])

    for k in range(0, depth, step):
        for x, y in boxes:
            left, right = product_inputs(x, y, k)
            rect = [x*h, (x+1)*h, y*w, (y+1)*w]
            args = [left, right] + ([chains[x, y]] if k else [])
            chains[x, y] = emit('accumulate_nt' if k else 'overwrite_nt', 'acc', rect+[k, k+step],
                                'fp32', 'matrix', args)
            if k+step == depth and not defer:
                finish(x, y, rect)
    if defer:
        for x, y in boxes:
            finish(x, y, [x*h, (x+1)*h, y*w, (y+1)*w])
    sequence = sorted(range(len(events)), key=lambda j: not events[j]['outer'])
    require(all(p < j for i in events for j in i['users'] for p in [i['id']]), 'cycle')
    extension = dict(assembly=assembly, quantum=[128, 128],
                     load_k=step if assembly == 'vector' else 128,
                     cast_k=step if assembly == 'vector' else 128) if grouped else {}
    if granularity is not None:
        extension['granularity'] = granularity
    return dict(**extension, version='rv-group-panel-v2' if grouped else 'rv-output-panel-v1', op=op, shape=list(shape), tile=list(tile),
                cores=ranks, groups=groups, cluster=list(cluster), walk=order, cache=cache,
                keep=keep, defer=defer, panel=prefix, owners=owners, clusters=outer,
                rank_grid=[groups, cols], loops=[rows, width], nodes=events, order=sequence,
                strides=dict(X=depth, W=depth, Y=n, scale=depth//128, bias=1),
                noalias=True, execution_allowed=False)


def expand(plan, rank):
    """Resolve a real rank and epoch, in emitted order, including prologue reloads."""
    require(type(rank) is int and 0 <= rank < plan['cores'], 'work item')
    outer = 2 if plan['walk'] == 'column' else 0
    last = None
    local = {}
    event = 0
    for loop, box in enumerate(plan['clusters'][rank]):
        for j in plan['order']:
            node = plan['nodes'][j]
            if node['outer'] and last == box[outer]:
                continue
            role = node['role']
            m, _, n, _ = box
            rect = node['rect']
            delta = {'X': [m, m, 0, 0], 'scale': [n//128, n//128, 0, 0],
                     'bias': [n, n], 'bias32': [n, n]}
            for key in ('W', 'converted', 'scale_view', 'scaled', 'piece'):
                delta[key] = [n, n, 0, 0]
            start = delta.get(role, [m, m, n, n, 0, 0])
            absolute = [x+y for x, y in zip(rect, start)]
            deps = [local[k] for k in node['args']]
            yield dict(node, rect=absolute, rank=rank, loop=loop, issue=event, deps=deps)
            local[j] = event
            event += 1
        last = box[outer]


def traffic(plan, rank):
    counts = Counter()
    volume = Counter()
    readers = Counter()
    for e in expand(plan, rank):
        counts[e['kind']] += 1
        readers.update(e['deps'])
        if e['engine'] in ('load', 'store'):
            r = e['rect']
            area = (r[1]-r[0]) * ((r[3]-r[2]) if len(r) == 4 else 1)
            volume[e['role']] += area * (1 if e['dtype'] == 'e4m3fn' else 2)
    return dict(operations=dict(counts), logical_bytes=dict(volume),
                max_readers=max(readers.values(), default=0))


def output_leases(graph, slots=1, merge=1):
    """Coalesce consecutive complete M rectangles before touching physical IR.

    Logical writes remain individually visible to the graph consumer. A fused
    write consumes the union of the rounded slots and has exactly one drain.
    No independently issued stores may be outstanding across a drain.
    """
    h, w, _ = graph['tile']
    a, b = graph['cluster']
    require(type(slots) is int and type(merge) is int and slots in (1, 2, 4)
            and merge in (1, slots) and h % 64 == 0 and w % 64 == 0
            and (slots == 1 or (b == 1 and a % slots == 0)), 'output rectangles')
    if graph.get('granularity') == 1:
        require(h * merge <= 1024, 'joined output exceeds verified rectangle')
    nodes, order = graph['nodes'], graph['order']
    rounds = [i for i in order if nodes[i]['kind'] == 'round']
    writes = [i for i in order if nodes[i]['kind'] == 'write']
    require(len(rounds) == len(writes) == a*b, 'incomplete writes')
    by_id, bundles, result = {}, [], []
    for i, (src, sink) in enumerate(zip(rounds, writes)):
        lo, hi, x, y = nodes[src]['rect']
        require(nodes[src]['users'] == [sink] and nodes[sink]['args'] == [src]
                and nodes[sink]['rect'] == [lo, hi, x, y] and hi-lo == h and y-x == w
                and (b > 1 or lo == i*h), 'store source')
        by_id[src] = by_id[sink] = i % slots
    for start in range(0, len(writes), merge):
        out = writes[start:start+merge]
        require(len(out) == merge and (merge == 1 or all(
            nodes[q]['rect'] == [(start+i)*h, (start+i+1)*h, 0, w]
            for i, q in enumerate(out))), 'rectangle union')
        bundles.append(dict(logical=out, sources=rounds[start:start+merge],
                            origin=nodes[out[0]]['rect'][::2], height=h*merge,
                            pitch=graph['strides']['Y'], drain=True))
    for idx in order:
        if idx not in writes:
            result.append(idx)
        else:
            offset = writes.index(idx)
            if (offset+1) % merge == 0:
                result.append(writes[offset+1-merge])
    return dict(slots=slots, merge=merge, issues=result, bundles=bundles,
                rotation=[by_id.get(i) for i in range(len(nodes))])
