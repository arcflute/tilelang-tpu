# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Finite reference on logical FP16 coordinates. No lane or SDK emulation."""
from hashlib import sha256
from itertools import permutations
from struct import pack, unpack

from .rv_mapping_types import wire_equal
from .rv_native_facts import need


def interleave(left, right, image, producers):
    """Every read/write linearization of a load and a binary arithmetic task."""
    need(left['kind']=='load' and right['kind']=='add', 'load and add required')
    count = 0
    bad = None
    actions = ('load_read','load_write','lhs','rhs','add_write')
    for path in permutations(actions):
        if (path.index('load_read')>path.index('load_write') or
                max(path.index('lhs'),path.index('rhs'))>path.index('add_write')):
            continue
        count += 1
        seen = dict(image)
        for n,step in enumerate(path):
            if step=='load_write':
                seen[left['dest']] = left['name']
            elif step in ('lhs','rhs'):
                j = int(step=='rhs')
                key = right['reads'][j]
                if producers[j]!=seen.get(key) and bad is None:
                    bad = dict(prefix=list(path[:n+1]),slot=key,expected=producers[j],
                               actual=seen.get(key),operand=j)
            elif step=='add_write':
                seen[right['dest']] = right['name']
    return dict(orders=count, first_error=bad)


def _tile(arg, positions=None):
    lo,hi = arg['region']
    need(arg['dtype']=='float16' and [lo[1]-lo[0],hi[1]-hi[0]]==[4,32], 'tile')
    if arg['space']=='GMEM':
        return 'G'+str(arg['owner'])+str(arg['region'])
    need(arg['space']=='LMEM' and arg['shape']==[4,32] and lo[0]==hi[0]==0, 'local tile')
    return arg['instance'] if positions is None else 'L'+str(positions[arg['owner']])


def _half(v):
    return unpack('<e',pack('<e',v))[0]


def _apply(kind, args):
    if kind=='add':
        left,right = args
        return tuple(_half(a+b) for a,b in zip(left,right))
    value, = args
    return value


def _bytes(tile):
    return pack('<128e',*tile)


def _input(key, seed):
    # Deliberately different streams for each parameter and tile region.
    return tuple(_half((int.from_bytes(sha256(
        (str(seed)+key+str(i)).encode()).digest()[:2],'little')-32768)/8192)
        for i in range(128))


def _access(op,positions=None):
    nargs = {'tl.tpu.copy':[1,2],'tl.tpu.add':[2,1,1]}[op['operation']]
    args = op['accesses']
    need(wire_equal([a['mode'] for a in args],nargs) and
         wire_equal([a['operand'] for a in args],list(range(len(nargs)))), 'access signature')
    keys = [_tile(a,positions) for a in args]
    dest = keys[nargs.index(2)]
    kind = 'add' if len(keys)==3 else 'load' if keys[0].startswith('G') else 'store'
    return kind,[k for k,mode in zip(keys,nargs) if mode==1],dest


def values(shadow, case, seed=731, *, allocation_order=None):
    """Compare every operand, value version, consumer and observable store."""
    original = shadow['storage_reference']['original_facts']['operations']
    actual = shadow['allocated_facts']['operations']
    addresses = shadow['actual_addresses']
    problem = shadow['native_problem']
    limits = shadow['allocation_limits']
    sizes = [b['size'] for b in problem['buffers']]
    need(len(addresses)==len(sizes)==len(set(addresses)) and sum(sizes)<=limits['budget']
         and all(n==64 for n in sizes), 'independent footprint')
    intervals = sorted([a,a+n] for a,n in zip(addresses,sizes))
    for j,(lo,hi) in enumerate(intervals):
        need(type(lo) is int and lo>=0 and lo%problem['alignment']==0 and hi<=problem['capacity']
             and (j==0 or intervals[j-1][1]<=lo)
             and all(a>=hi or b<=lo for a,b in limits['reserved']), 'physical collision')
    names = [s['name'] for s in case['source']]
    order = [i for g in case['groups'] for i in g]
    need(len(original)==len(names)==len(actual) and len(set(names))==len(names)
         and sorted(order)==list(range(len(names))), 'source count')
    physical = list(range(len(order)))
    if allocation_order is not None:
        # Physical definitions follow the parent TIR. Only the issue order
        # inside its sole prepared pair can differ.
        parent = []
        for group in case['groups']:
            parent.extend(sorted(group, key=lambda i: case['issued'][i]['kind']=='add'))
        need(wire_equal(parent, allocation_order), 'wrong parent allocation order')
        physical = [parent.index(i) for i in order]
    inputs, defs, results, reads, uses = {}, {}, {}, {}, {}
    for i,op in enumerate(original):
        kind, keys, dest = _access(op)
        need(wire_equal(dict(kind=kind,reads=keys,dest=dest,name=names[i]),case['source'][i]),
             'source role')
        labels, data = [], []
        for j,k in enumerate(keys):
            if k.startswith('G'):
                inputs[k] = _input(k,seed)
                v = k
                data.append(inputs[k])
            else:
                v = defs[k]
                uses.setdefault(v,[]).append([i,j])
                data.append(results[v])
            labels.append(v)
        results[i] = _apply(kind,data)
        reads[i] = labels
        defs[dest] = i
    pending = {i:len(v) for i,v in uses.items()}
    slots, store, history, per_group = {}, [], [], []
    peak = 0
    rank = 0
    for group in case['groups']:
        old = dict(slots)
        if len(group)==2:
            a,b = group
            if allocation_order is not None and case['issued'][a]['kind']=='add':
                a,b = b,a
            pair = interleave(case['issued'][a],case['issued'][b],
                              {k:names[v[0]] for k,v in old.items()},[names[q] for q in reads[b]])
            need(pair['first_error'] is None,'overlapping read before completion')
            per_group.append([a,b,pair])
        writes, end_reads = {}, []
        for i in group:
            kind, keys, dest = _access(actual[physical[rank]],addresses)
            row = case['issued'][i]
            need((kind,keys,dest,names[i])==(row['kind'],row['reads'],row['dest'],row['name'])
                 and kind==case['source'][i]['kind'], 'allocated instruction')
            labels, data = [], []
            for k in keys:
                if k.startswith('G'):
                    value,tile = k,inputs[k]
                else:
                    value,tile = old[k]
                    end_reads.append(value)
                labels.append(value)
                data.append(tile)
            need(wire_equal(labels,reads[i]),'ordered definition or iteration')
            tile = _apply(kind,data)
            need(_bytes(tile)==_bytes(results[i]), 'FP16 projection mismatch')
            if kind=='store':
                need(dest==case['source'][i]['dest'],'GMEM destination')
                store.append(i)
            else:
                need(dest not in writes and (dest not in old or not pending[old[dest][0]]),
                     'stale reader or same-group overwrite')
                writes[dest] = (i,tile)
            history.append(dict(source=i,version=row['bindings'],inputs=labels,uses=uses.get(i,[]),
                                dest=dest,fp16=sha256(_bytes(tile)).hexdigest()))
            rank += 1
        live = set(writes)|{k for k,(v,_) in old.items() if pending.get(v,0)}
        peak = max(peak,len(live)*64)
        for v in end_reads:
            pending[v] -= 1
        slots.update(writes)
    need(not any(pending.values()) and store==[i for i,t in enumerate(case['source'])
         if t['kind']=='store'], 'consumer or store omitted')
    return dict(seed=seed,logical_coordinates=128,rounding='binary16 per Add, finite test',
                values=history,interleavings=per_group,active=peak,reserved=sum(sizes),
                highest_end=intervals[-1][1],ranges=intervals,device_numeric='UNKNOWN')
