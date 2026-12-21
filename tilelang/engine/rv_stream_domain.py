# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Pure domain checks for hierarchical RV experiments. No dispatch authority."""
from functools import lru_cache
from .rv_stream_plan import require
from .rv_stream_fragments import graph


def early_histogram(plan, exhaustive=False):
    """Count orders only. A count state cannot stand in for a timing state."""
    nodes, edges, _ = graph(plan, 128, 'U2A', 2)
    count = plan['count']
    require(count <= (2 if exhaustive else 6), 'count bound')
    mask = [sum(1 << j for j in row) for row in edges]
    def visit(used):
        if used == (1 << len(nodes))-1:
            return (1,)+(0,)*count
        result = [0]*(count+1)
        for i, (task,col,_) in enumerate(nodes):
            if used>>i & 1 or mask[i] & ~used:
                continue
            advance = task%4==2 and col==0 and not (used >> (task//4*6+1) & 1)
            for n,v in enumerate(visit(used | (1 << i))):
                if v:
                    result[n+advance] += v
        return tuple(result)
    if not exhaustive:
        visit = lru_cache(None)(visit)
    return visit(0)


def verify_counts(events, supplied):
    """Decode three features using actual peer membership and positions."""
    require(len(supplied)==3 and all(type(x) is int for x in supplied), 'counter type')
    positions = {}
    for index, (task, start, size) in enumerate(events):
        require(all(type(i) is int for i in (task,start,size)) and size>0 and
                start>=0 and task>=0,'fragment')
        positions.setdefault(task,[]).append(index)
    require(len(positions)%4==0 and set(positions)==set(range(len(positions))), 'role set')
    a=w=h=0
    for c in range(2,len(positions),4):
        a+=positions[c][0]<max(positions[c-1][-1],positions[c-2][-1])
        w+=positions[c+1][0]<positions[c][-1]
        for nxt in (c+2,c+3):
            h+=nxt in positions and positions[nxt][0]<positions[c][-1]
    require(tuple(supplied)==(a,w,h),'stale issue features')


def distribute(total, cores, mode='linear', group=1, stagger=False):
    """One group of independent work items with exhaustive exclusive ownership."""
    require(type(cores) is int and cores in (1,2,4) and type(total) is int
            and 0<=total<=65536 and type(group) is int and group>0
            and mode in ('linear','cyclic','group') and type(stagger) is bool, 'domain')
    sets = [[] for _ in range(cores)]
    for t in range(total):
        if mode=='linear':
            rank=t//((total+cores-1)//cores)
        else:
            rank=(t//(group if mode=='group' else 1))%cores
        sets[rank].append(t)
    for i,items in enumerate(sets):
        if stagger and items:
            offset=i%len(items)
            items[:]=items[offset:]+items[:offset]
    owners(sets,total,cores)
    return sets


def owners(sets,total,cores):
    require(len(sets)==cores and all(type(t) is int for row in sets for t in row)
            and sorted(t for row in sets for t in row)==list(range(total)), 'ownership')


def tile_domain(rows,cols,width,cores,mode='linear',group=1,stagger=False):
    require(all(type(v) is int and 0<v<1<<31 for v in (rows,cols,width)) and
            rows%64==cols%width==width%64==0 and width<=16384
            and rows*cols*2<1<<32, 'affine bounds')
    tiles=distribute(rows//64*(cols//width),cores,mode,group,stagger)
    offsets=[[2*((t//(cols//width))*64*cols+(t%(cols//width))*width)
              for t in row] for row in tiles]
    require(all(s+126*cols+2*width<=2*rows*cols for row in offsets for s in row),'last address')
    return dict(tiles=tiles,bytes=offsets,pitch=cols*2,work=[len(r)*64*width for r in tiles])
