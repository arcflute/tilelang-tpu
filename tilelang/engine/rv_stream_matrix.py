# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Typed local dependence graph and rank ownership for NT matrix studies.

A graph models a reusable output tile. No registration or dispatch here.
"""
from itertools import product
from .rv_stream_plan import require
from .rv_stream_domain import owners


def partition(m, n, height, width, ranks, groups, traversal='row'):
    require(all(type(x) is int and x>0 for x in (m,n,height,width,groups,ranks))
            and ranks in (1,2,4) and ranks%groups==0 and traversal in ('row','column','rotate'),
            'grid')
    y,x = (m+height-1)//height,(n+width-1)//width
    require(x*y<=65536,'grid bound')
    members = [[] for _ in range(ranks)]
    for i,j in product(range(y),range(x)):
        row = i//((y+groups-1)//groups)
        col = j//((x+ranks//groups-1)//(ranks//groups))
        members[row*(ranks//groups)+col].append(i*x+j)
    for r,seq in enumerate(members):
        if traversal=='column':
            seq.sort(key=lambda v:(v%x,v//x))
        elif traversal=='rotate' and seq:
            j=r%len(seq)
            seq[:]=seq[j:]+seq[:j]
    owners(members,x*y,ranks)
    def rect(t):
        i,j = divmod(t,x)
        return [i*height,min((i+1)*height,m),j*width,min((j+1)*width,n)]
    boxes = [[rect(t) for t in row] for row in members]
    require(sum((b-a)*(d-c) for row in boxes for a,b,c,d in row)==m*n,'output grid')
    return boxes


def tile_graph(op, box, depth, step, versions=2, cache=True):
    """Build SSA, storage reuse and configuration dependencies for one owner."""
    require(op in ('gemm','bias_silu','w8a16') and type(depth) is int
            and 0<depth<=65536 and versions in (1,2,3) and step in (64,128,256,512,1024,2048),
            'matrix domain')
    a,b,c,d = box
    require(0<=a<b and 0<=c<d and (op!='w8a16' or step<=128),'rectangle')
    graph,producer,readers,last,config = [],{},{},{},{}
    def emit(name,slot,inputs,dtype,span,unit):
        i=len(graph)
        incoming=[]
        for key in inputs:
            j=producer[key]
            incoming.append([j,'RAW'])
            readers[key].add(i)
        if slot in producer:
            incoming.append([producer[slot],'WAW'])
            incoming.extend([j,'WAR'] for j in sorted(readers[slot]) if j!=i)
        if unit in last:
            incoming.append([last[unit],'FIFO'])
        last[unit]=i
        config[slot]=config.get(slot,0)+1
        graph.append(dict(i=i,kind=name,slot=slot,inputs=list(inputs),dtype=dtype,range=span,
                          engine=unit,generation=config[slot],edges=incoming))
        producer[slot]=i
        readers[slot]=set()
    scale_range=None
    for j,k in enumerate(range(0,depth,step)):
        end=min(k+step,depth)
        x,w,y='X'+str(j%versions),'W'+str(j%versions),'D'+str(j%versions)
        matrix='bf16' if op=='w8a16' else 'fp16'
        emit('activation',x,[],matrix,[a,b,k,end],'load')
        emit('weight',w,[],'e4m3' if op=='w8a16' else matrix,[c,d,k,end],'load')
        if op=='w8a16':
            scale=[c//128,(d-1)//128+1,k//128,(end-1)//128+1]
            if scale!=scale_range or not cache:
                emit('scale','scale',[],'bf16',scale,'load')
                scale_range=scale
            emit('convert',y,[w],'bf16',[c,d,k,end],'vector')
            emit('broadcast','broadcast',['scale'],'bf16',[c,d,k,end],'vector')
            emit('dequant',y,[y,'broadcast'],'bf16',[c,d,k,end],'vector')
            w=y
        operands=[x,w]+(['acc'] if j else [])
        emit('accumulate_nt' if j else 'overwrite_nt','acc',operands,'fp32',[*box,k,end],'matrix')
    if op=='bias_silu':
        emit('bias','bias',[],'fp16',[c,d],'load')
        emit('broadcast_bias','bias32',['bias'],'fp32',box,'vector')
        emit('add','acc',['acc','bias32'],'fp32',box,'vector')
        emit('silu','acc',['acc'],'fp32',box,'vector')
    emit('round','out',['acc'],matrix,box,'vector')
    emit('write','global',['out'],matrix,box,'store')
    return graph


def schedule_tile(nodes, share=False, serial=False, rates=(3,3,1,5)):
    """Nonpreemptive list scheduling. Duration priors are relative units."""
    require(all(type(n) is int and n>0 for n in rates),'positive durations')
    ready_at, engines, schedule = {},{},[]
    remaining=set(range(len(nodes)))
    while remaining:
        choices=[]
        for i in remaining:
            n=nodes[i]
            deps=set(p for p,_ in n['edges'])
            if not deps<=ready_at.keys():
                continue
            u=n['engine']
            name='single' if serial else 'math' if share and u in ('vector','matrix') else u
            t=max(engines.get(name,0),max((ready_at[j] for j in deps),default=0))
            choices.append((t,i,name,rates[('load','store','vector','matrix').index(u)]))
        require(choices,'cyclic dependence')
        begin,j,port,duration=min(choices)
        engines[port]=ready_at[j]=begin+duration
        remaining.remove(j)
        schedule.append([j,begin,begin+duration])
    return schedule


def proposals(op, m,n,k,cores):
    """Independent output tiles. The slowest rank determines the local component."""
    options=[]
    for h,w,step in product((64,128),(64,128),(64,128)):
        g=tile_graph(op,[0,min(h,m),0,min(w,n)],k,step)
        critical=max(max(x[2] for x in schedule_tile(g,share)) for share in (False,True))
        for ng in (1,2,4):
            if cores%ng:
                continue
            for travel in ('row','column','rotate'):
                grid=partition(m,n,h,w,cores,ng,travel)
                costs=[]
                for row in grid:
                    miss=len(row)
                    changes=sum((item[0] if travel=='row' else item[2]) !=
                                (prev[0] if travel=='row' else prev[2])
                                for item,prev in zip(row[1:],row))
                    costs.append(miss*critical+changes)
                options.append(dict(tile=[h,w,step],groups=ng,traversal=travel,
                                    loads=list(map(len,grid)),cost=max(costs)))
    return sorted(options,key=lambda v:(v['cost'],v['tile'],v['groups'],v['traversal']))
