# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Versioned fragment scheduling for the explicit RV study exporter only.

The partial order is a requirement on the backend. It neither proves data
visibility nor permits any production change to synchronization.
"""
from .rv_stream_plan import require, resources, verify
from .rv_stream_windows import estimate, pressure, costs, rankings
from .rv_stream_layout import valid

SPLITS = dict(U0='', U1='ABC', U2A='AC', U2B='BC', U3='CW', U4='ABCW',
              U5='ABCW', stream='BCW', fringe='BC')


def graph(plan, width, policy, pieces):
    """Build atomic read/write edges before choosing any parent issue order."""
    verify(plan)
    require(policy in SPLITS and type(pieces) is int and pieces in (2,4)
            and type(width) is int and width % (pieces*64) == 0 and width > 0,
            'fragment geometry')
    step = width//pieces
    nodes, deps, edges, writers, readers, prev = [], [], [], {}, {}, {}

    def link(parent, kind, slot, offset):
        deps[-1].add(parent)
        edges.append([parent, len(nodes)-1, kind, slot, offset])

    for t in range(plan['count']*4):
        i, k = divmod(t, 4)
        keys = resources(t, plan['versions'], plan['window'])
        edge = i in (0,plan['count']-1)
        split = 'ABCW'[k] in SPLITS[policy] and (policy not in ('U5','fringe') or edge)
        n = step if split else width
        for col in range(0, width, n):
            idx = len(nodes)
            nodes.append([t,col,n])
            deps.append(set())
            if k in prev:
                link(prev[k], 'FIFO', 'ABCW'[k], col)
            prev[k] = idx
            for key in keys:
                write = k == 'ABC'.index(key[0])
                for a in range(col, col+n, step):
                    unit = key,a
                    if write:
                        if unit in writers:
                            link(writers[unit], 'WAW', key, a)
                            require(unit in readers, 'missing final use')
                            link(readers.pop(unit),'WAR',key,a)
                        writers[unit] = idx
                    else:
                        require(unit in writers and unit not in readers, 'missing producer')
                        link(writers[unit], 'RAW', key, a)
                        readers[unit] = idx
    require(set(readers)==set(writers), 'unconsumed fragment')
    return nodes, deps, edges


def ready(deps, done):
    return [k for k, req in enumerate(deps) if k not in done and req <= done]


def prefixes(deps, done=()):
    """Exhaustive reference for small tests only."""
    require(len(deps) <= 10, 'bounded enumeration')
    if len(done) == len(deps):
        yield done
    for i in ready(deps, set(done)):
        yield from prefixes(deps, done+(i,))


def opportunities(events):
    last, first = {}, {}
    for j,(t,_,_) in enumerate(events):
        first.setdefault(t,j)
        last[t] = j
    early = sum(any(last.get(t-d,-1)>j for d in (1,2))
                for t,j in first.items() if t%4==2)
    store = sum(last.get(t-1,-1)>j for t,j in first.items() if t%4==3)
    prefetch = sum(last.get(t+2-t%4,-1)>first[t+4]
                   for t,j in first.items() if t%4<2 and t+4 in first)
    return early, store, prefetch


def beam(plan, nodes, deps, problem, layout, width, rates, objective, limit):
    """Retain full prefix identity, including access and descriptor history."""
    require(type(limit) is int and 1<=limit<=96 and objective in ('early','write','free'),
            'fragment frontier')
    paths, proposed, pruned = [()], 0, 0
    for _ in nodes:
        pool = []
        for order in paths:
            for i in ready(deps,set(order)):
                proposed += 1
                seq = order+(i,)
                events = [nodes[j] for j in seq]
                e = estimate(events, plan, width, rates)
                conflict, = costs(problem,pressure(e['activity']),[layout])
                # Count a consumer while later pieces are still pending.
                done = set(seq)
                delayed = {x[0] for j,x in enumerate(nodes) if j not in done}
                first = {t for t,c,n in events if c==0}
                active_math = sum(t%4==2 and bool({t-1,t-2}&delayed) for t in first)
                active_store = sum(t%4==3 and t-1 in delayed for t in first)
                early, write, _ = opportunities(events)
                feature = (write+active_store if objective=='write' else
                           early+active_math if objective=='early' else 0)
                # Prefer short queues in a tie. No assumed hardware queue capacity.
                backlog = sum(t['release']>e['windows'][-1]['issue'] for t in e['windows'])
                cost = e['makespan'] + conflict/(32*width) + backlog*rates[3]
                pool.append(((-feature,cost,e['cfg'],e['switches']),seq))
        require(pool, 'cycle')
        pruned += max(0,len(pool)-limit)
        paths = [seq for _,seq in sorted(pool)[:limit]]
    return [nodes[i] for i in paths[0]], dict(expanded=proposed, pruned=pruned,
                                               status='BOUNDED' if pruned else 'complete')


def replay(plan, width, policy, pieces, events):
    nodes, deps, edges = graph(plan, width, policy, pieces)
    ids = {tuple(n):i for i,n in enumerate(nodes)}
    done, position, active, peak = set(), {}, set(), 0
    step = width//pieces
    for j,node in enumerate(events):
        require(all(type(x) is int for x in node), 'fragment types')
        idx = ids.get(tuple(node))
        require(idx is not None and idx not in done and deps[idx]<=done, 'not ready')
        done.add(idx)
        position[idx]=j
        t,col,n = node
        for s in resources(t,plan['versions'],plan['window']):
            for a in range(col,col+n,step):
                if 'ABC'.index(s[0]) == t%4:
                    require((s,a) not in active,'live alias')
                    active.add((s,a))
                else:
                    require((s,a) in active,'early use')
        peak = max(peak, len(active)*step*2)
        for s in resources(t,plan['versions'],plan['window']):
            if 'ABC'.index(s[0]) != t%4:
                for a in range(col,col+n,step):
                    active.remove((s,a))
    require(len(done)==len(nodes) and not active,'incomplete drain')
    return dict(pattern=policy,pieces=pieces,events=events,waves=[events],peak=peak,
                version='rv-fragments-v1',opportunities=list(opportunities(events)),
                edges=[[position[a],position[b],k,s,c] for a,b,k,s,c in edges],
                equivalent_small_tile=policy=='U4')


def propose(plan,width,problem,base,options):
    """Alternate a bounded order proposal, layout and a second order search."""
    require(plan['window']==plan['count'] and plan['versions']==[2]*3 and
            1<=plan['count']<=8 and valid(problem,base), 'fragment scope')
    pattern, pieces = options['pattern'], options['pieces']
    rates = options['rates']
    nodes, deps, _ = graph(plan,width,pattern,pieces)
    policy = options['objective']
    def search(addr):
        return beam(plan,nodes,deps,problem,addr,width,rates,policy,options['limit'])
    first, budget = search(base)
    contiguous = [node for g in plan['groups'] for task in g for node in nodes if node[0]==task]
    ranks, _ = rankings(problem,first,plan,width,rates,base)
    winner = dict(zip(sorted(base),ranks[0][-1]))
    require(options['placement'] in ('baseline','window') and
            options['order'] in ('contiguous','search','refine'), 'test design')
    chosen = base if options['placement']=='baseline' else winner
    events = contiguous if options['order']=='contiguous' else first
    refined = None
    if options['order']=='refine':
        events, refined = search(chosen)
    reg = replay(plan,width,pattern,pieces,events)
    if options['order']!='contiguous' and policy!='free':
        require(reg['opportunities'][int(policy=='write')]>0, 'no interleaving')
    # Re-evaluate the realized sequence. Reference arms must keep their assigned layout.
    table, _ = rankings(problem,events,plan,width,rates,base)
    position = next(i for i,r in enumerate(table)
                    if r[-1]==tuple(chosen[s] for s in sorted(base)))
    state = estimate(events,plan,width,rates)
    return reg, chosen, dict(policy='window-v1',options=options,baseline=base,proposal=first,
            preferred=winner,search=budget,refined=refined,changed=events!=first,
            layout_count=len(ranks),proposal_cost=ranks[0][:3],windows=state,
            cost=table[position][:3],rank=position,
            strictly_better=sum(row[0]<table[position][0] for row in table),
            tie_break='combined, independent, shared, sorted slot addresses',
            reason='fixed control' if chosen==base else 'first pass, final order rescored',
            time_units='relative scenario only', queue_limit='UNKNOWN')
