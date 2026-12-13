# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Secondary placement on a frozen mixed plan. No task search or executable output."""
from collections import Counter
from itertools import combinations, product

from .rv_contracts import digest
from .rv_dependency_trace import PAGE, supported

VERSION = 'synthetic-v2-address-study-v1'


TAIL_VERSION = 'synthetic-v2-address-study-v2'
PRUNED_VERSION = 'synthetic-v2-address-study-v3'


def validate(options):
    keys = {'version','mode','attempts','replays'}
    if type(options) is dict and options.get('version') in (TAIL_VERSION, PRUNED_VERSION):
        keys.add('max_end')
        limit = options.get('max_end')
        if (options.get('mode') != 'unknown' or (limit is not None and
                (type(limit) is not int or not 0 < limit < 2**32))):
            raise ValueError('invalid synthetic shortlist limit')
    if (type(options) is not dict or set(options)!=keys or
            options['version'] not in (VERSION,TAIL_VERSION,PRUNED_VERSION) or options['mode'] not in ('history','current','snapshot','unknown')
            or any(type(options[k]) is not int or not 1 <= options[k] <= cap
                   for k,cap in [('attempts',4096),('replays',4)])):
        raise ValueError('bounded synthetic V2 address study required')


def eligible(s):
    return bool(s['rebound_plan'].get('load_tr')) and supported(s)


def _contacts(s):
    groups, adds = [], []
    start = 0
    ops = s['allocated_facts']['operations']
    for wait in s['C_check']['waits']:
        end = wait['after_nodes']
        pair = []
        for op in ops[start:end]:
            local = [a['owner'] for a in op['accesses'] if a['space']=='LMEM']
            if op['operation']=='tl.tpu.add':
                adds.append(local)
                pair.append(local)
            elif op['accesses'][1]['space']=='LMEM':
                pair.append(local[0])
        if len(pair)==2 and type(pair[0]) is int and type(pair[1]) is list:
            groups.append(pair)
        start = end
    return groups,adds


def propose(s, plan, options):
    """Visit all single edits before extending them to ordered two-owner edits.

    Each charged edit names one previously enumerated parent (or the root).
    Even rejected single edits are available as parents, e.g. for swaps.
    """
    validate(options)
    if not eligible(s):
        raise ValueError('unsupported address projection')
    p,limits,base = s['native_problem'],s['allocation_limits'],s['actual_addresses']
    alignment,bank = p['alignment'],p['bank_size']
    sizes = [b['size'] for b in p['buffers']]
    groups,adds = _contacts(s)
    def score(x):
        def cross(unit):
            return sum(any(x[d]//unit==x[a]//unit for a in aa) for d,aa in groups)
        inner = sum(x[i]//bank==x[j]//bank for aa in adds for i,j in combinations(aa,2))
        return [cross(PAGE),cross(bank),inner,sum(sizes),max(a+b for a,b in zip(x,sizes)),
                sum(a!=b for a,b in zip(x,base))]
    involved = set()
    for d,aa in groups:
        for a in aa:
            if base[d]//bank == base[a]//bank or base[d]//PAGE == base[a]//PAGE:
                involved.update([d,a])
    domain = set(base)
    for step in (PAGE,bank):
        domain.update(range(0,p['capacity'],step))
    domain.update(x+b for x,b in zip(base,sizes))
    domain.update(y for _,y in limits['reserved'])
    domain = sorted({(x+alignment-1)//alignment*alignment for x in domain})
    # Reject a newly shared pair even if a different pair stopped sharing.
    separate = {(i,j) for aa in adds for i,j in combinations(aa,2) if base[i]//bank!=base[j]//bank}
    original = score(base)
    limit = options.get('max_end')
    if limit is not None and original[4] > limit:
        raise ValueError('reference outside synthetic end limit')

    bounded = options['version'] == PRUNED_VERSION
    if bounded and (alignment != 64 or sizes != [64]*len(base)):
        raise ValueError('bounded domain requires aligned 64-byte slots')
    end = min(p['capacity'],limit) if limit is not None else p['capacity']
    # A colliding partial edit can participate in a valid exchange. Only
    # remove points that cannot be valid even in isolation.
    domains = {i:[a for a in domain if a != base[i] and
                  (not bounded or a+sizes[i] <= end)] for i in sorted(involved)}

    def choices():
        for count in (1,2):
            for owners in combinations(sorted(involved),count):
                sets = [domains[i] for i in owners]
                for values in product(*sets):
                    x = base[:]
                    for i,value in zip(owners,values):
                        x[i] = value
                    yield x
    costs, feasible, rejected = [], [], Counter()
    limited = False
    for x in choices():
        if len(costs)==options['attempts']:
            limited = True
            break
        intervals = sorted((a,a+b) for a,b in zip(x,sizes))
        if intervals[-1][1] > p['capacity']:
            reason = 'outside'
        elif any(lo < b and hi > a for lo,hi in intervals for a,b in limits['reserved']):
            reason = 'reserved'
        elif any(b>c for (_,b),(c,_) in zip(intervals,intervals[1:])):
            reason = 'overlap'
        else:
            cost = score(x)
            if any(x[i]//bank==x[j]//bank for i,j in separate):
                reason = 'extra_intra_add'
            elif limit is not None and cost[4] > limit:
                reason = 'tail_limit'
            else:
                costs.append([x,cost])
                if cost < original:
                    feasible.append((cost,x))
                continue
        costs.append([x,reason])
        rejected[reason] += 1
    finalists = []
    if feasible:
        finalists.append(min(feasible)[1])
        compact = min(feasible,key=lambda t:(t[0][0],t[0][4],t[0][5],t))[1]
        if compact!=finalists[0] and options['replays']>1:
            finalists.append(compact)
    result = dict(request=dict(options),plan=digest(plan),baseline=base[:],original=original,
                attempts=len(costs),rejected=dict(rejected),limited=limited,records=costs,
                finalists=finalists)
    if bounded:
        def cardinality(widths):
            return sum(widths) + sum(a*b for a,b in combinations(widths,2))
        original_count = cardinality([len(domain)-1]*len(domains))
        total = cardinality([len(v) for v in domains.values()])
        result['domain'] = dict(bound=end, owner_points=[[i,v] for i,v in domains.items()],
            original=original_count, removed=original_count-total, retained=total,
            unvisited=total-len(costs), submitted=[costs.index([x,score(x)]) for x in finalists])
    if options['version'] in (TAIL_VERSION, PRUNED_VERSION):
        # Holes use addressable space, not the independent reservation budget.
        def hole(x):
            end = min(p['capacity'],limit) if limit is not None else p['capacity']
            used = [(a,a+b) for a,b in zip(x,sizes)] + list(limits['reserved'])
            cursor = largest = 0
            for a,b in sorted(used,key=lambda interval:interval[0]):
                largest = max(largest,min(end,a)-cursor)
                cursor = max(cursor,b)
            return max(largest,end-cursor)
        result['shortlist'] = dict(
            proposals=[next(i for i,(x,_) in enumerate(costs) if x==winner)
                       for winner in finalists],
            untested_improvements=len(feasible)-len(finalists),
            ties_or_worse=sum(isinstance(c,list) and c>=original for _,c in costs),
            duplicates=len(costs)-len({tuple(x) for x,_ in costs}),
            largest_free=[hole(x) for x in [base]+finalists],
            quota=options['replays'], search='BOUNDED' if limited else 'PREFIX_COMPLETE')
    return result


def mapping(spec, s):
    """The materialized addresses, including bank envelopes, are a new mapping."""
    from .rv_plan_verify import verify_plan
    from .rv_backend_mapping import describe_mapping
    from .rv_mapping_types import mapping_rules
    from .rv_evidence import collect_evidence
    from .rv_mapping_verify import check_mapping
    p,c,ctx = (spec[k] for k in ('program','contract','context'))
    q = s['rebound_plan']
    checked = verify_plan(p,q,c,ctx)
    evidence = collect_evidence(p,c,ctx)
    rules = mapping_rules('synthetic','all_prior_tasks')
    desc = describe_mapping(p,q,c,ctx,checked,evidence,rules)
    result = check_mapping(p,q,c,ctx,checked,evidence,rules,desc).as_dict()
    if result['status']!='VALID_UNDER_CONTRACT':
        raise ValueError('actual mapping rejected')
    return dict(plan=digest(q),description=desc.as_dict(),validation=result)
