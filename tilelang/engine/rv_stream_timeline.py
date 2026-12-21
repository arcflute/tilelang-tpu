# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Experimental deterministic issue scoring in integer ticks. Never grants a dependency."""
from .rv_stream_plan import require
from .rv_stream_fragments import graph


def timeline(nodes, deps, order, width, shared, scale=1, service=(9,6,11), overhead=(2,1,1)):
    # One tick here denotes 1/width of a prior unit. No division per sub-transfer.
    tick = width*scale
    ports, ends, windows = {}, {}, []
    issue, last = 0, None
    for i in order:
        t, col, size = nodes[i]
        k = t%4
        family = max(0,k-1)
        port = 0 if shared and family==2 else family
        switch = family!=1 and last is not None and last!=family
        if family!=1:
            last = family
        issue += tick*(overhead[0]+overhead[1]*switch+overhead[2]*(col==0))
        start = max(issue,ports.get(port,0),max((ends[j] for j in deps[i]),default=0))
        ports[port] = ends[i] = start+service[family]*size*scale
        windows.append((issue,start,ends[i]))
    return max(ends.values(),default=0), windows


def search(plan, nodes, deps, width, options):
    service = options.get('service',[9,6,11])
    require(len(service)==3 and all(type(v) is int and 0<v<=10000 for v in service),'rates')
    method = options['method']
    require(method in ('critical','modulo','beam','mask','adaptive','fifo'), 'search')
    n = len(nodes)
    paths = [0]*n
    for i in reversed(range(n)):
        paths[i] = (6 if nodes[i][0]%4==2 else 10)*nodes[i][2]+max(
            (paths[j] for j in range(i+1,n) if i in deps[j]),default=0)
    def score(order):
        costs = [timeline(nodes,deps,order,width,s,service=service)[0] for s in (False,True)]
        return max(costs)+sum(costs)
    if method=='mask':
        require(options['pattern']=='U2A' and 0<=options['mask']<2**plan['count'],'mask')
        order = []
        for i in range(plan['count']):
            mid = [3,1] if options['mask']>>i & 1 else [1,3]
            order.extend(6*i+j for j in [0,2,*mid,4,5])
        return order, dict(cost=score(order),mask=options['mask'])
    waves = {t:i for i,row in enumerate(plan['groups']) for t in row}
    def rank(i):
        t,c,_ = nodes[i]
        if method=='modulo':
            return (waves[t],plan['groups'][waves[t]].index(t),c)
        return (i,) if method=='fifo' else (-paths[i],t,c)
    def ready(seq):
        seen = set(seq)
        return sorted((i for i in range(n) if i not in seen and deps[i]<=seen),key=rank)
    # Always keep a legal incumbent even in bounded mode.
    base = []
    while len(base)<n:
        base.append(ready(base)[0])
    choices = [base]
    expansions = 0
    if method in ('beam','adaptive'):
        paths_left = [[]]
        for depth in range(n):
            pool = [s+[j] for s in paths_left for j in ready(s)]
            expansions += len(pool)
            bound = options.get('beam',12) if method=='beam' else (24 if depth<n//2 else 6)
            require(bound in (6,12,24,48),'beam bound')
            paths_left = sorted(pool,key=lambda s:(score(s),rank(s[-1]),s))[:bound]
        choices += paths_left
    best = min(choices,key=lambda s:(score(s),s))
    return best,dict(cost=score(best),incumbent=score(base),paths=len(choices),
                     expansions=expansions,status='BOUNDED')


def order_layouts(layouts, h, width, problem):
    from .rv_stream_hierarchy import views
    p = h['policy']
    nodes,deps,_ = graph(h['local'],width,p['pattern'],2)
    order = [nodes.index(e) for e in h['events']]
    accesses, last = [], {}
    for i,(task,col,length) in enumerate(h['events']):
        for key,off,_ in views(h,task,col,width):
            accesses.append((i,key,2*off,2*length,'ABC'.index(key[0])==task%4))
            last[key] = i
    sizes = {b['name']:b['size'] for b in problem['buffers']}
    live,peak = set(),0
    for i,key,*_ in accesses:
        live = {k for k in live if last[k]>=i}
        live.add(key)
        peak = max(peak,sum(sizes[k] for k in live))
    bank = problem['bank_size']
    costs = [0]*len(layouts)
    scenarios = []
    for shared in (True,False):
        length,windows = timeline(nodes,deps,order,width,shared,service=p.get("service",(9,6,11)))
        scenarios.append(dict(shared=shared,total=length,windows=windows))
        for idx,addr in enumerate(layouts):
            prev = []
            for i,key,a,size,write in accesses:
                _,x,y = windows[i]
                lo = addr[key]+a
                banks = set(range(lo//bank,(lo+size-1)//bank+1))
                for j,other,w in prev:
                    _,u,v = windows[j]
                    overlap = max(0,min(y,v)-max(x,u))
                    costs[idx] += overlap*len(other&banks)*(1+w+write)
                prev.append((i,banks,write))
    require(p['layout'] in ('base','best','alternate'),'layout')
    ranked = sorted(range(len(costs)),key=lambda i:(costs[i],max(layouts[i].values()),i))
    pick = 0 if p['layout']=='base' else ranked[0]
    if p['layout']=='alternate':
        pick = next(i for i in ranked if i!=0)
    return dict(peak=peak,layouts=layouts,scores=costs,ranked=ranked,chosen=pick,
                reason=p['layout'],scenarios=scenarios)
