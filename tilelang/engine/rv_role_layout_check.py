# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Reconstruct serial equalities and audit a complete, bounded placement prefix."""
from collections import Counter
from math import prod

from .rv_contracts import digest
from .rv_mapping_types import wire_equal
from .rv_native_facts import need

VERSION = 'synthetic-role-placement-v1'


def validate(req):
    need(type(req) is dict and set(req)=={'version','roles','attempts','replays'}
         and req['version']==VERSION and req['roles'] in ('inputs','inputs_and_output')
         and type(req['attempts']) is int and 1<=req['attempts']<=4096
         and type(req['replays']) is int and req['replays']==1, 'role study bounds')


def disposition(study,opt):
    if study['limited'] or (study['winner'] is not None and not opt['replays']):
        return 'BOUNDED'
    return 'NO_MATCH' if study['winner'] is None else 'MATERIALIZED'


def verify(study,opt,problem,base,limits,facts,plan):
    from .rv_address_feedback_check import contacts
    need(type(opt) is dict and set(opt)=={'version','reference','plan','baseline','equalities',
         'max_end','attempts','replays'} and opt['version']==VERSION and opt['plan']==digest(plan)
         and type(opt['attempts']) is int and 0<=opt['attempts']<=4096
         and type(opt['replays']) is int and 0<=opt['replays']<=1, 'unbound comparison')
    cap = problem['capacity']
    end = opt['max_end']
    need(end is None or (type(end) is int and 0<end<2**32), 'role end limit')
    end = min(end or cap,cap)
    bank = problem['bank_size']
    n = len(base)
    need(plan.get('load_tr') and n==len(problem['buffers'])<=16 and cap==262144
         and problem['alignment']==64 and all(b['size']==64 for b in problem['buffers'])
         and all(a['shape']==[4,32] for a in facts['allocations'])
         and n*64<=limits['budget'] and max(base)+64<=end, 'unsupported role geometry')
    fixed = {}
    eq = opt['equalities']
    need(type(eq) is list and len(eq) in (2,3), 'role count')
    for i,j,v in eq:
        need(all(type(t) is int for t in (i,j,v)) and 0<=j<n and 0<=i<32
             and fixed.setdefault(j,v)==v, 'bad owner equality')
    free = sorted(set(range(n))-set(fixed))
    need(len(free)<=2 and len(set(q[0] for q in eq))==len(eq), 'bad role scope')
    pairs,adds = contacts(facts,plan)
    radix = end//64
    volume = radix**len(free)
    count = min(volume,opt['attempts'])
    ok, failures = [], Counter()
    need(len(study['records'])==count, 'missing charged vector')
    for ordinal in range(count):
        # Unrank a Cartesian tuple instead of running the proposal iterator.
        x = [fixed.get(i) for i in range(n)]
        for power,i in enumerate(reversed(free)):
            x[i] = 64*((ordinal//radix**power)%radix)
        ids = [v//bank for v in x]
        if any(v%64 or v<0 or v+64>end for v in x):
            fee = 'bounds'
        elif any(a-64<v<b for v in x for a,b in limits['reserved']):
            fee = 'reserved'
        elif len(set(x))<n:
            fee = 'overlap'
        else:
            shared = [(a,b) for i,j,k in adds for a,b in ((i,j),(j,k),(i,k))
                      if ids[a]==ids[b]]
            if any(base[a]//bank!=base[b]//bank for a,b in shared):
                fee = 'extra_intra_add'
            else:
                fee = [sum(z[d] in (z[i],z[j],z[k]) for d,i,j,k in pairs)
                       for z in ([v>>13 for v in x],ids)]
                fee.extend([len(shared),n*64,max(x)+64,sum(x[i]!=base[i] for i in range(n))])
                ok.append((fee,x,ordinal))
        if type(fee) is str:
            failures[fee] += 1
        need(wire_equal(study['records'][ordinal],[x,fee]), 'role cost or order')
    best = min(ok) if ok else None
    trials = [best[1]] if best and opt['replays'] else []
    expected = dict(request=digest(opt),domain=volume,attempts=count,records=study['records'],
                    limited=count<volume,rejected=dict(failures),winner=best[2] if best else None,
                    finalists=trials)
    need(wire_equal(study,expected), 'role shortlist or budget')
    return trials


def audit(real,spec,cfg,view,base,original,comparison,result):
    """After individual verification, follow ordered roles into the actual replay."""
    from . import rv_execution_check, rv_snapshot_check, rv_scope_text_check, rv_mixed_prefix_check
    from .rv_mixed_completion import decode
    try:
        req = cfg['role_study']
        validate(req)
        prior = comparison['study']['attempts']
        charged = len(comparison['trials'])
        root = base['shadow']
        plan = spec['plan']
        sources = base['staged']['case']
        order = [i for group in sources['groups'] for i in group]
        eq = []
        for role in view['roles'][:3 if req['roles']=='inputs_and_output' else 2]:
            i = role['source']
            op = root['allocated_facts']['operations'][order.index(i)]
            dest, = [a for a in op['accesses'] if a['mode']==2 and a['space']=='LMEM']
            need(role['selected']['owner']==dest['owner'], 'mixed owner mismatch')
            eq.append([i,dest['owner'],role['serial']['address']])
        opt = dict(version=VERSION, reference=digest(view), plan=digest(plan),baseline=digest(base),
                   equalities=eq, max_end=cfg['execution_study']['max_end'],
                   attempts=min(4096-prior,req['attempts']),replays=min(4-charged,1))
        s = result['study']
        trials = verify(s,opt,root['native_problem'],root['actual_addresses'],
                        root['allocation_limits'],root['allocated_facts'],plan)
        head = dict(options=opt,study=s,real='retain_native',execution_allowed=False,
                    proposals=prior+s['attempts'],replays=charged+len(trials),status=disposition(s,opt))
        if not trials:
            return 'MATCHED' if wire_equal(result,head) else 'INVALID'
        r = result['trial']
        sh = r['shadow']
        need(wire_equal(trials,[sh['actual_addresses']]) and
             wire_equal(sh['address_trial'],dict(study=digest(s),rank=0)) and
             r['plan_digest']==digest(plan) and sh['source_identity']==root['source_identity']
             and wire_equal(sh['allocation_limits'],root['allocation_limits'])
             and wire_equal(sh['native_problem'],root['native_problem']), 'changed assignment')
        case = decode(real,spec,sh,cfg)
        need(wire_equal(r['staged']['case'],case) and all(
            wire_equal(case[k],sources[k]) for k in ('groups','source','prefixes','limits','credits'))
            and wire_equal(r['staged']['consumers'],base['staged']['consumers'])
            and wire_equal(r['staged']['source_values'],base['staged']['source_values']),
            'changed graph')
        for i,owner,address in eq:
            need(case['issued'][i]['dest']=='L'+str(address)
                 and sh['actual_addresses'][owner]==address,'unmet serial address')
        request = cfg['execution_study']
        decision = result['choice']
        need(rv_execution_check._audit_choice(r,dict(selected='baseline',trials=[]),
             request,decision)=='MATCHED','incorrect constrained entity')
        export = dict(request=digest(request),decision=digest(decision),roots=digest([view,opt,s]),
                      selected='baseline',plan=digest(plan),entity=digest(r),positions=trials[0],
                      allocated_ir=sh['schedule_after_address'],protected_text=sh['schedule_source'],
                      execution_allowed=False)
        prefix = result['prefix']
        need(rv_mixed_prefix_check.check(real,spec,r,cfg,export,prefix)=='MATCHED',
             'role prefix')
        if 'order_study' in cfg:
            from .rv_order_check import validate as validate_order
            validate_order(cfg)
            head['control'] = 'NOT_REQUESTED'
        else:
            overlay = result['snapshot']
            need(rv_snapshot_check.check(r,decision,cfg['snapshot_study'],overlay)=='MATCHED',
                 'role control')
            head['snapshot'] = overlay
        before = original['chosen']['edges']
        after = decision['chosen']['edges']
        comparable = ('UNKNOWN' if before is None or after is None else
                      'equal_edges' if sorted(before)==sorted(after) else 'different_edges')
        head.update(trial=r,choice=decision,export=export,prefix=prefix,
                    comparison=comparable)
        if 'snapshot' in head and overlay['status']=='CONDITIONAL' and comparable=='equal_edges':
            text = result['native']
            need(rv_scope_text_check.check(real,spec,r,cfg,export,prefix,decision,overlay,text)
                 =='MATCHED','role V3')
            head.update(native=text)
        return 'MATCHED' if wire_equal(head,result) else 'INVALID'
    except (ValueError,TypeError,LookupError,AttributeError,RecursionError,StopIteration):
        return 'INVALID'
