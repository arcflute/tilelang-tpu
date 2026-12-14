# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Check fixed-plan address experiments using source events and actual use positions."""
from collections import Counter

from .rv_contracts import digest
from .rv_mapping_types import wire_equal
from .rv_native_facts import need


def contacts(facts,plan):
    """Recover owner pairs by marker and access mode, independently of proposal scores."""
    operations = iter(facts['operations'])
    result,adds,group = [],[],[]
    for e in plan['events']:
        if e['kind']=='issue':
            op = next(operations,None)
            need(op is not None,'missing operation')
            args = op['accesses']
            owners = [a['owner'] for a in args if a['space']=='LMEM']
            if len(owners)==3:
                adds.append(owners)
                group.append(('arithmetic',owners))
            elif len(owners)==1:
                group.append(('read' if args[0]['space']=='LMEM' else 'write',owners[0]))
            else:
                raise ValueError('unknown access class')
        elif e['kind']=='wait':
            if len(group)==2 and group[0][0]=='write' and group[1][0]=='arithmetic':
                result.append([group[0][1], *group[1][1]])
            group = []
    need(not group and next(operations,None) is None,'incomplete placement coverage')
    return result,adds


def verify(study,options,problem,base,limits,facts,plan):
    """Enumerate the charged prefix with independent nested loops and group tests.

    Only replay slots from this exact experiment may differ from the default.
    The ordinary placement checker remains mandatory for the reference.
    """
    if options.get('version') == 'synthetic-role-placement-v1':
        from .rv_role_layout_check import verify as verify_roles
        return verify_roles(study, options, problem, base, limits, facts, plan)
    bounded = options.get('version') == 'synthetic-v2-address-study-v3'
    v2 = bounded or options.get('version') == 'synthetic-v2-address-study-v2'
    keys = {'version','mode','attempts','replays'}
    end = None
    if v2:
        keys.add('max_end')
        end = options['max_end']
        need(options['mode']=='unknown' and (end is None or
             (type(end) is int and 0 < end < 2**32 and max(base)+64 <= end)), 'reference end')
    need(set(options)==keys and (v2 or options['version']=='synthetic-v2-address-study-v1') and
         options['mode'] in ('unknown','current','snapshot','history') and
         type(options['attempts']) is int and 1<=options['attempts']<=4096 and
         type(options['replays']) is int and 1<=options['replays']<=4,'study scope')
    cap,bank = problem['capacity'],problem['bank_size']
    n = len(base)
    need(plan.get('load_tr') and cap==262144 and problem['alignment']==64 and
         all(b['size']==64 for b in problem['buffers']) and
         all(a['shape']==[4,32] for a in facts['allocations']) and
         len(problem['buffers'])==n<=16 and n*64<=limits['budget'],'study geometry')
    pairs,adds = contacts(facts,plan)
    active = set()
    for d,*args in pairs:
        for i in args:
            if any(base[d]//unit == base[i]//unit for unit in (8192,bank)):
                active.update((i,d))
    points = set(base).union(range(0,cap,bank),range(0,cap,8192))
    points.update(v+64 for v in base)
    for lo,hi in limits['reserved']:
        points.add(hi+(-hi%64))
    points = sorted(points)

    maximum = cap if end is None else min(end,cap)
    # Derive independent per-owner domains from the verified problem.
    kept = {}
    for i in sorted(active):
        last = maximum - problem['buffers'][i]['size']
        kept[i] = [v for v in points if v != base[i] and (not bounded or v <= last)]

    def trials():
        for i in sorted(active):
            for v in kept[i]:
                yield base[:i]+[v]+base[i+1:]
        for i in sorted(active):
            for j in sorted(active):
                if j<=i:
                    continue
                for v in kept[i]:
                    for u in kept[j]:
                        yield base[:i]+[v]+base[i+1:j]+[u]+base[j+1:]

    def cost(x):
        masks = [v>>13 for v in x]
        banks = [v//bank for v in x]
        covers = [sum(z[d] in {z[i],z[j],z[k]} for d,i,j,k in pairs) for z in (masks,banks)]
        inner = sum((banks[i]==banks[j])+(banks[i]==banks[k])+(banks[j]==banks[k])
                    for i,j,k in adds)
        return covers+[inner,n*64,max(x)+64,n-sum(x[j]==base[j] for j in range(n))]

    best,short = None,None
    competitive, other = {}, 0
    counts = Counter()
    initial = cost(base)
    examined = 0
    limited = False
    for x in trials():
        if examined==options['attempts']:
            limited = True
            break
        if max(x)>cap-64:
            score = 'outside'
        elif any(a-64<v<b for a,b in limits['reserved'] for v in x):
            score = 'reserved'
        elif len(set(x))!=n:
            score = 'overlap'
        else:
            score = cost(x)
            if any(base[i]//bank!=base[j]//bank and x[i]//bank==x[j]//bank
                   for a,b,c in adds for i,j in ((a,b),(b,c),(a,c))):
                score = 'extra_intra_add'
            elif end is not None and max(x)>end-64:
                score = 'tail_limit'
            elif score<initial:
                competitive[tuple(x)] = examined
                long_key = (score,x)
                short_key = (score[0],score[4],score[5],score,x)
                if best is None or best>long_key:
                    best = long_key
                if short is None or short>short_key:
                    short = short_key
            else:
                other += 1
        if isinstance(score,str):
            counts[score] += 1
        need(wire_equal([x,score],study['records'][examined]),'wrong search prefix or cost')
        examined += 1
    finalists = []
    if best is not None:
        finalists.append(best[-1])
        if options['replays']>=2 and best[-1]!=short[-1]:
            finalists.append(short[-1])
    expected = dict(request=options,plan=digest(plan),baseline=base,original=initial,
                    attempts=examined,rejected=dict(counts),limited=limited,finalists=finalists)
    if bounded:
        need(all(type(b['size']) is int for b in problem['buffers']) and
             type(problem['alignment']) is int, 'slot representation')
        def count(widths):
            total = previous = 0
            for width in widths:
                total += width*(1+previous)
                previous += width
            return total
        full = count(sum(p!=base[i] for p in points) for i in sorted(active))
        left = count(map(len,kept.values()))
        expected['domain'] = dict(bound=maximum,owner_points=[[i,kept[i]] for i in sorted(active)],
            original=full, removed=full-left, retained=left, unvisited=left-examined,
            submitted=[competitive[tuple(x)] for x in finalists])
        need(examined==min(left,options['attempts']) and limited==(left>examined), 'charge')
    if v2:
        def gap(x):
            boundary = cap if end is None else min(cap,end)
            free = [(0,boundary)]
            for lo,hi in list(limits['reserved']) + [(v,v+64) for v in x]:
                free = [(l,h) for a,b in free for l,h in ((a,min(lo,b)),(max(hi,a),b)) if l<h]
            return max((b-a for a,b in free),default=0)
        expected['shortlist'] = dict(proposals=[competitive[tuple(x)] for x in finalists],
            untested_improvements=len(competitive)-len(finalists), ties_or_worse=other, duplicates=0,
            largest_free=list(map(gap,[base]+finalists)), quota=options['replays'],
            search='BOUNDED' if limited else 'PREFIX_COMPLETE')
    need(len(study['records'])==examined and wire_equal(
        {k:v for k,v in study.items() if k!='records'}, expected), 'budget or decision mismatch')
    return finalists


def verify_mapping(spec,shadow,observed):
    from .rv_mapping_verify import check_mapping
    from .rv_plan_verify import verify_plan
    from .rv_evidence import collect_evidence
    from .rv_mapping_types import mapping_rules
    p,c,ctx = (spec[k] for k in ('program','contract','context'))
    q = shadow['rebound_plan']
    validated = verify_plan(p,q,c,ctx)
    result = check_mapping(p,q,c,ctx,validated,collect_evidence(p,c,ctx),
                           mapping_rules('synthetic','all_prior_tasks'),observed['description']).as_dict()
    need(wire_equal(observed,dict(plan=digest(q),description=observed['description'],validation=result))
         and result['status']=='VALID_UNDER_CONTRACT','post-placement mapping')


def verify_choice(comparison, baseline, plan, options):
    """Check the outer choice after checking each schedule, including non-selection."""
    from .rv_mixed_check import reject_permissions
    from .rv_dependency_trace import supported
    reject_permissions(comparison)
    s = baseline['shadow']
    if options.get('version') in ('synthetic-v2-address-study-v2','synthetic-v2-address-study-v3'):
        end = options['max_end']
        sizes = [b['size'] for b in s['native_problem']['buffers']]
        addresses = s['actual_addresses']
        need(len(addresses)==len(sizes) and (end is None or
             (type(end) is int and all(a+b<=end for a,b in zip(addresses,sizes)))),
             'reference outside synthetic end limit')
    selected = 'baseline'
    reason = 'outside_v2_projection'
    expected = {'trials','reason','selected'}
    if plan.get('load_tr') and supported(s):
        expected.add('study')
        study = comparison['study']
        targets = verify(study,options,s['native_problem'],s['actual_addresses'],
                         s['allocation_limits'],s['allocated_facts'],plan)
        need(len(comparison['trials'])==len(targets),'missing or extra replay')
        for i,item in enumerate(comparison['trials']):
            other = item['shadow']
            need(wire_equal([other['actual_addresses'],other['address_trial']],
                            [targets[i],dict(study=digest(study),rank=i)]), 'trial order')
            need(item['plan_digest']==baseline['plan_digest']==digest(plan) and
                 wire_equal(other['native_problem'],s['native_problem']) and
                 wire_equal(item['requirements'],baseline['requirements']) and
                 item['status']=='OBSERVED' and item['staged']['status']=='VALID_UNDER_CONTRACT'
                 and item['dependency_check']=='MATCHED' and item['physical_check']['status']=='MATCHED'
                 and item['physical']['identity']!=baseline['physical']['identity'],
                 'trial source or validation')
            for field in ('current','snapshot','source','before','after'):
                need(wire_equal([r[field] for r in item['dependency']['issues']],
                                [r[field] for r in baseline['dependency']['issues']]),
                     'counter shift on relocation')
        if targets and options['mode']=='history':
            selected,reason = 0,'synthetic_history_preference'
        elif targets:
            reason = 'no_address_credit_for_counter_or_unknown_mode'
        else:
            reason = 'bounded_no_improvement'
    else:
        need(comparison['trials']==[], 'unavailable placement experiment')
    need(set(comparison)==expected and comparison['reason']==reason and
         wire_equal(comparison['selected'],selected), 'unsupported placement choice')
