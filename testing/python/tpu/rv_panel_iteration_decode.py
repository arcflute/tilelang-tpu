# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent consumer for full-K, row-major, rectangular NT paths.

Input is the sequence of actual descriptor writes and issues on one path,
plus the externally checked problem and assignment. No compiler imports.
It infers the prefetch point. It never uses a schedule to advance the trace.
"""
from collections import Counter


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def layout(problem, addresses, shape, tile, cluster, merge, versions, *, weight_layout='compact', binding=None, reload=False, tail_window=None,
           window=None):
    h, w, k = tile
    a, b = cluster
    if window is not None:
        check(type(window) is int and type(merge) is int and merge in (1, 2, 4)
              and window in (1, 2, 4, 8) and window % merge == a % window == 0
              and h in (64, 128, 256, 512) and w in (128, 256, 512)
              and h * merge <= 1024 and k == 2048, 'physical rectangle window')
    else:
        check(merge in (2, 4), 'joined legacy output')
        window = merge
    check(k == shape[2] and b == 1 and a % merge == 0
          and h % 64 == w % 64 == 0 and versions in (1, 2), 'full-K rectangle')
    sizes = {row['name']: row['size'] for row in problem['buffers']}
    check(len(sizes) == problem['buffer_count'] == len(problem['buffers'])
          and sizes.keys() == addresses.keys(), 'allocation set')
    length = h//64*w*2
    keys = sorted((n for n in sizes if n.startswith('X')), key=lambda n: int(n[1:]))
    weights = sorted(n for n in sizes if n.startswith('W'))
    check(type(reload) is bool, 'weight policy')
    if reload:
        check(versions == 1 and a == merge and binding == dict(local=0, tr=0, gr=0)
              and weight_layout == 'compact', 'separate destinations')
        weights.sort(key=lambda name: int(name[1:]))
    check(len(keys) == a and len(weights) == (a if reload else versions), 'input allocation count')
    if versions == 2:
        check(weights[1] == weights[0]+'_v1', 'weight generation')
    acc = ['acc%d_0' % i for i in range(a)]
    expected = dict.fromkeys(keys, h//64*k*2)
    expected.update(dict.fromkeys(weights, w//64*k*2))
    expected.update(dict.fromkeys(acc, length*2))
    if tail_window is not None:
        check(type(tail_window) is bool and not reload and versions == 2
              and binding == dict(tr=1, gr=1, local=1) and a == merge, 'carry domain')
        expected['acc0_0_v1'] = length*2
    expected['out'] = length*merge
    check(expected == sizes, 'local byte counts')
    # The packed control appends only the additional weight version.
    check(weight_layout == 'compact' or
          (weight_layout == 'separate_bank' and versions == 2), 'weight policy')
    end = 0
    bank = problem['bank_size']
    align = problem['alignment']
    check(align >= 64 and bank % align == 0 and
          problem['capacity'] == bank*problem['bank_count'], 'allocator geometry')
    # Equal-sized reservations retain declaration order. A smaller join
    # may have the same size as an accumulator.
    original = [*keys, weights[0], *acc[:window], 'out', *acc[window:]]
    packed = sorted(original, key=lambda name: -sizes[name])
    if tail_window is not None:
        packed.append('acc0_0_v1')
    if binding is not None:
        check(type(binding) is dict and set(binding) == {'local', 'tr', 'gr'} and
              all(type(x) is int and x in range(3) for x in binding.values())
              and versions == (2 if binding['local'] == 1 else 1), 'binding policy')
    high = binding is not None and binding['local'] == 2
    for key in packed + (weights if high else weights[1:]):
        end = (end+align-1)//align*align
        if key in weights[1:] and weight_layout == 'separate_bank':
            end += (-end) % bank
        if high and key == weights[0] and end < sum(sizes.values()):
            end += sizes[key]
            continue
        check(type(addresses[key]) is int and addresses[key] == end, 'unexpected assignment or overlap')
        end += sizes[key]
    check(end <= problem['capacity'], 'local bounds')
    return keys, weights, acc, end


def recover(calls, rank, shape, tile, grid, cluster, merge, addresses, problem,
            versions, bases, *, weight_layout='compact', binding=None, reload=False, tail_window=None,
           window=None):
    """Validate a complete rank, inferring W coordinates from the GR operands."""
    m, n, k = shape
    h, w, _ = tile
    a, _ = cluster
    gm, gn = grid
    check(type(rank) is int and 0 <= rank < gm*gn and
          m % (gm*a*h) == n % (gn*w) == 0, 'rank domain')
    epochs, width = m//(gm*a*h), n//(gn*w)
    xkeys, wkeys, acc, _ = layout(problem, addresses, shape, tile, cluster, merge, versions,
                                        weight_layout=weight_layout, binding=binding, reload=reload, tail_window=tail_window,
                                        window=window)
    if window is None:
        window = merge
    lengths = (m*k, n*k, m*n)
    spans = sorted((lo, lo+size*2) for lo, size in zip(bases, lengths))
    check(len(spans) == 3 and all(lo % 64 == 0 and 0 <= lo < hi <= 2**48
          for lo, hi in spans) and all(b <= c for (_, b), (c, _) in zip(spans, spans[1:])),
          'global buffers')
    # The original descriptor order is part of the control. The extra
    # weight gets its own GR and the next free TR before the join register.
    serial = [*xkeys, wkeys[0], *acc[:window], *range(merge), *acc[window:], *wkeys[1:]]
    if tail_window is not None:
        serial.append('acc0_0_v1')
    check(len(serial) <= 23, 'tensor register pressure')
    tr = {key: 8+i for i, key in enumerate(serial)}
    tr['out'] = 31
    events, positions, pending = [], [], []
    generation, reads = Counter(), {}
    current, written = {}, set()
    primary, alternate = 8+a, 9+2*a+merge
    if binding and binding['tr']:
        check(alternate < 31, 'reserved TR')
    occupied = {}
    step = h//64*w*2
    cursor = 0
    last_wait = -1

    def take(*spec):
        nonlocal cursor
        check(cursor < len(calls) and list(spec) == list(calls[cursor]), 'field or issue %d %s' % (cursor, spec[0]))
        cursor += 1

    def configure(key, nr, nc, dtype=16):
        t = tr[key]
        addr = addresses['out']+step*key if type(key) is int else addresses[key]
        take('cfgtr', t, (dtype//16 << 60)+addr)
        take('cfgtr_shape', t, (1 << 48)+(nr << 32)+(1 << 16)+nc)
        generation[t] += 1

    def dma(g, key, tensor, row, col, nr, nc):
        stride = n if tensor == 2 else k
        offset = (row*stride+col)*2
        take('cfggr', g, (0x1030 << 48)+bases[tensor]+offset)
        take('cfggr_shape', g, (1 << 48)+(nr << 32)+(1 << 16)+nc)
        take('cfggr_ncstride', g, (lengths[tensor] << 32)+stride)
        take('cfggr_hwstride', g, (stride << 32)+1)
        generation[g] += 1
        if tensor == 2:
            take('dma_st', g, tr[key])
        else:
            take('dma_ld', tr[key], g)
        return offset

    def record(kind, j, row, col, src, dst, regs, off=None):
        nonlocal last_wait
        i = len(events)
        deps = [current[t] for t in src]
        for d in deps:
            events[d]['consumers'].append(i)
        if dst is not None:
            if dst in current:
                old = current[dst]
                check(old <= last_wait and events[old]['consumers']
                      and max(events[old]['consumers']) <= last_wait, 'live overwrite')
            current[dst] = i
        ids = []
        for t in regs:
            check(generation[t] > 0, 'undefined descriptor')
            key = (t, generation[t])
            reads.setdefault(key, []).append(i)
            ids.append(list(key))
        rec = dict(rank=rank, epoch=epoch, iteration=j, kind=kind, row=row, col=col,
                   offset=off, inputs=deps, issue=i, call=cursor-1, descriptors=ids,
                   consumers=[], src=src, dst=dst, wait_before=last_wait)
        events.append(rec)
        pending.append(i)
        if dst is None:
            take('sync_i', 0xdeadbeef, 0)
            last_wait = i
            for idx in pending:
                events[idx]['boundary'] = i
            pending.clear()

    take('cfg_lanemask', (1 << 64)-1)
    for epoch in range(epochs):
        top = (rank//gn*epochs+epoch)*a*h
        left = rank % gn*width*w
        for r, key in enumerate(xkeys):
            configure(key, h, k)
            off = dma(32, key, 0, top+r*h, 0, h, k)
            record('activation', 0, top+r*h, 0, [], key, [32, tr[key]], off)
        # Consume the non-weight skeleton. Locate loads by the actual
        # destination register, then resolve the global address independently.
        issued = nt = cvt = stores = 0

        def load():
            nonlocal issued
            if cursor >= len(calls) or calls[cursor][0] != 'cfgtr' or calls[cursor][1] not in {
                    primary, alternate}:
                return
            check(issued < width, 'prefetch past rank limit')
            ver = issued % versions
            key = wkeys[ver]
            if binding:
                tr[key] = (primary, alternate)[int(binding['tr'] == 2 or
                                                     binding['tr'] == 1 and issued % 2)]
                g = 35 if binding['gr'] == 2 or binding['gr'] == 1 and issued % 2 else 33
            else:
                g = 33+ver*2
            for resource in (g, tr[key], key):
                if resource in occupied:
                    prior = events[occupied[resource]]
                    check(len(prior['consumers']) == a and
                          max(prior['consumers']) <= last_wait, 'live W binding')
                occupied[resource] = len(events)
            configure(key, w, k)
            base = calls[cursor][2] % (1 << 48)
            j, rem = divmod(base-bases[1]-left*k*2, w*k*2)
            check(j == issued and not rem and j < width, 'weight ownership or generation')
            off = dma(g, key, 1, left+j*w, 0, w, k)
            positions.append([epoch, j, nt, cvt, stores])
            record('weight', j, left+j*w, 0, [], key, [g, tr[key]], off)
            issued += 1

        def destination(j, r):
            if tail_window is not None and j % 2 and not r:
                return 'acc0_0_v1'
            return acc[r]

        def matrix(j, r):
            nonlocal nt
            x, b, d = xkeys[r], wkeys[r if reload else j % versions], destination(j, r)
            check(b in current and events[current[b]]['iteration'] == j
                  and events[current[b]]['epoch'] == epoch, 'stale or missing W')
            configure(d, h, w, 32)
            take('cfg_quant', 0)
            take('cfg_satu', 0, 0)
            take('fmm2_nt', tr[d], tr[x], tr[b], 0, 0, 0)
            record('overwrite_nt', j, top+r*h, left+j*w, [x, b], d, [tr[x], tr[b], tr[d]])
            nt += 1

        for j in range(width):
            col = left+j*w
            if reload:
                # One immutable global view, one independently materialized
                # and consumed local copy for each row. No extra wait.
                for copy, key in enumerate(wkeys):
                    configure(key, w, k)
                    if not copy:
                        off = dma(33, key, 1, col, 0, w, k)
                        positions.append([epoch, j, nt, cvt, stores])
                    else:
                        take('dma_ld', tr[key], 33)
                    record('weight', j, col, 0, [], key, [33, tr[key]], off)
                issued += 1
            for base_row in range(0, a, window):
                for r in range(base_row, base_row+window):
                    if not reload:
                        load()
                    if not (tail_window and j and r == 0):
                        matrix(j, r)
                if not reload:
                    load()
                if tail_window and j+1 < width:
                    matrix(j+1, 0)
                for start in range(base_row, base_row+window, merge):
                    for v in range(merge):
                        r = start+v
                        d = destination(j, r)
                        if not start:
                            configure(v, h, w)
                        take('cfg_satu', 0, 1)
                        take('cfg_round_mode', 0)
                        take('cvt_f2f', tr[v], tr[d])
                        record('round', j, top+r*h, col, [d], v, [tr[d], tr[v]])
                        cvt += 1
                        if not reload and window == a == merge and tail_window is None:
                            load()
                    src = 'out' if merge > 1 else 0
                    if merge > 1:
                        configure(src, h*merge, w)
                    off = dma(34, src, 2, top+start*h, col, h*merge, w)
                    record('write', j, top+start*h, col, list(range(merge)), None,
                           [tr[src], 34], off)
                    for v in range(merge):
                        tile_id = (top+(start+v)*h, col)
                        check(tile_id not in written, 'duplicate write')
                        written.add(tile_id)
                    stores += 1
        check(issued == width, 'weight count')
    check(cursor == len(calls) and not pending and len(written) == epochs*width*a,
          'trailing command or missing drain')
    for e in events:
        kind = e['kind']
        count = {'activation': width, 'weight': 1 if reload else a, 'overwrite_nt': 1, 'round': 1, 'write': 0}
        check(len(e['consumers']) == count[kind], 'incomplete readers')
        e['last_reader'] = max(e['consumers'], default=e['issue'])
        e['release'] = events[e['last_reader']]['boundary']
        e['descriptor_last'] = [max(reads[tuple(q)]) for q in e['descriptors']]
    return events, positions


def validate_cut(positions, cluster_m, merge, after_nt, tail_window=None, *, window=None, after_round=None):
    """Bind an independently frozen policy after recovery, including the drains."""
    if window is None:
        window = merge
    check(type(window) is int and window > 0 and window % merge == cluster_m % window == 0,
          'incompatible cut and output')
    check(after_nt is None or type(after_nt) is int and 1 <= after_nt <= cluster_m,
          'prefetch point')
    late = after_round is not None
    check(not late or (type(after_round) is int and 0 < after_round <= window
                       and window == cluster_m == merge == after_nt and tail_window is None),
          'unsupported conversion boundary')
    for _, j, nt, cvt, stores in positions:
        if not j or after_nt is None:
            expected = j*cluster_m
            completed = expected - (merge if tail_window and j else 0)
        else:
            expected = (j-1)*cluster_m+after_nt
            completed = expected//window*window
            if after_nt == cluster_m:
                completed -= window
        check((nt, cvt, stores) == (expected, completed+(after_round if late and j else 0),
                                     completed//merge),
              'observed prefetch boundary')
