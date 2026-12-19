# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent command prefix and event-ideal checks on fully drained V2 groups."""
from math import prod
from time import monotonic

from .rv_contracts import digest
from .rv_issue_samples import MODES, check as check_samples
from .rv_mapping_types import wire_equal
from .rv_native_facts import need


def _dag(group, members, issued, edges, boundary, prepare=False, parallel=None):
    """Local predecessors as event names. No mask or transition oracle imports."""
    pred = {}
    host = []
    for i in members:
        for name in ('configure','submit','return'):
            host.append((name,i))
    if prepare:
        host.sort(key=lambda step: step[0]!='configure')
    if parallel is not None and len(members)==2:
        # The first setup belongs to DMA, independent of submission order.
        load, = (i for i in members if issued[i]['kind']=='load')
        add, = (i for i in members if issued[i]['kind']=='add')
        host[:2] = [('configure',load), ('configure',add)]
        if parallel:
            host.insert(2, ('parallel_open',group))
            host.append(('parallel_close',group))
    enter, leave = ('enter_wait',group), ('leave_wait',group)
    host.extend([enter,leave])
    for j,node in enumerate(host):
        pred[node] = set(host[j-1:j]) if j else set()
    for i in members:
        op = issued[i]
        submit = ('submit',i)
        last, pub = ('last_configuration_read',i), ('publish',i)
        pred[last] = {submit}
        pred['configuration_reusable',i] = {enter,pub,last}
        reads = set()
        for n in range(len(op['reads'])):
            read = ('read'+str(n),i)
            pred[read] = {submit}
            pred['release'+str(n),i] = {read}
            reads.add(read)
        pred['produce',i] = reads
        pred['write',i] = {('produce',i)}
        pred[pub] = {('write',i),last}
        for name in ('target_reusable','device_visible','return_credit'):
            pred[name,i] = {pub}
        if op['kind']=='store':
            pred['synthetic_host_visible',i] = {pub}
        for parent,child in edges:
            if child==i:
                for node in reads if boundary=='read' else {pub}:
                    pred[node].add(('publish',parent))
    pred[leave] = set(pred)-{leave}
    return pred


def _ideals(graph, capacity, budget, deadline):
    nodes = list(graph)
    bits = {node:1<<i for i,node in enumerate(nodes)}
    controls = {key[0] for key in nodes if key[0] in ('parallel_open', 'parallel_close')}
    need(len(nodes)<=32+len(controls),'local action bound')
    requirements = [(bits[n],sum(bits[p] for p in graph[n])) for n in nodes]
    frontier = [0]
    seen = {0}
    pubs = {b:n[1] for n,b in bits.items() if n[0]=='publish'}
    pubmask = sum(pubs)
    first = set()
    cost = 0
    while frontier:
        state = frontier.pop()
        for bit,req in requirements:
            if state & bit or state & req != req:
                continue
            if bit & pubmask and not state & pubmask:
                first.add(pubs[bit])
            cost += 1
            nxt = state | bit
            if nxt not in seen:
                frontier.append(nxt)
                seen.add(nxt)
        if len(seen)>capacity or cost>budget or monotonic()>deadline:
            raise TimeoutError('independent action-set budget')
    need((1<<len(nodes))-1 in seen,'unreachable cut')
    return len(seen)-1,cost,sorted(first)


def _path(graph, witness, edges, boundary):
    taken = set()
    for node in witness['prefix']:
        key = tuple(node)
        need(len(key)==2 and type(key[1]) is int and key not in taken
             and graph[key]<=taken,'witness skipped a predecessor')
        taken.add(key)
    label,task = witness['action']
    need(type(task) is int and label in ('read0','read1','write','publish'),'probe action')
    missing = [i for i,j in edges if task==j and ('publish',i) not in taken]
    blocked = label.startswith('read') if boundary=='read' else label=='publish'
    key = (label,task)
    need(missing and key not in taken and wire_equal(witness['missing'],missing)
         and witness['blocked'] is blocked and set(witness)=={'prefix','action','missing','blocked'},
         'witness publication')
    need(graph[key]-taken == ({('publish',i) for i in missing} if blocked else set()),
         'wrong blocking action')
    return key


def reference(case, edges, boundary, witnesses=(), *, prepare=False, parallel=None):
    """Independent P0 projection. Applicable only after unrestricted safety checks.

    Disjoint group footprints, singleton full-drain cuts and fixed definitions
    make each local done set determine memory, rights and the host position.
    """
    need(case['profile']=='P0' and boundary in ('read','publish'), 'unsupported reference')
    states, transitions, first = 2,1,[]  # initial and completed wrapper
    graph = {}
    deadline = monotonic()+30
    for g,members in enumerate(case['groups']):
        need(1<=len(members)<=min(2,case['credits']), 'group size')
        ops = [case['issued'][i] for i in members]
        if len(ops)==2:
            a,b = ops
            need(not set(a['fields']).intersection(b['fields'])
                 and a['dest'] not in b['reads']+[b['dest']] and b['dest'] not in a['reads']
                 and (a['kind']=='add') != (b['kind']=='add'), 'nonseparable group')
        if parallel is not None:
            need(type(parallel) is bool and prepare is True, 'scope requires preconfiguration')
        local = _dag(g,members,case['issued'],edges,boundary,prepare,parallel)
        ds,dt,pubs = _ideals(local,100001-states,1000000-transitions,deadline)
        states += ds
        transitions += dt
        first.append(pubs)
        if g:
            entry, = (key for key,parents in local.items() if not parents)
            local[entry].add(('leave_wait',g-1))
        graph.update(local)
    if witnesses:
        expected = set()
        for _,child in edges:
            for n in range(len(case['issued'][child]['reads'])):
                expected.add(('read'+str(n),child))
            if boundary=='publish':
                expected.update([('write',child),('publish',child)])
        actual = [_path(graph,w,edges,boundary) for w in witnesses]
        need(len(actual)==len(expected) and set(actual)==expected, 'missing probe')
    return dict(states=states,transitions=transitions,first_publishers=first,
                completion_orders=prod(map(len,first)))


def _verify_fields(mode, receipt, scenario):
    """Count original-side publications at the group boundary, not at the consumer."""
    rows = receipt['sampling']['samples']
    groups = receipt['staged']['case']['groups']
    ops = receipt['shadow']['allocated_facts']['operations']
    sides = [int(op['operation']!='tl.tpu.add') for op in ops]
    edges = []
    seen = 0
    fields = scenario['fields']
    need(len(rows)==len(fields)==len(ops),'command count')
    for g,members in enumerate(groups):
        d = [base+sides[:seen].count(i) for i,base in enumerate((12,37))]
        for offset,index in enumerate(members):
            k = seen+offset
            side = sides[k]
            other = 1-side
            sample = rows[k].get(mode)
            low = None
            if mode=='history':
                low = receipt['dependency']['issues'][k]['history']
            elif mode=='current':
                low = rows[k]['before'][other] & 0xfffff
            elif mode!='unknown':
                low = sample['pair'][other] & 0xfffff
            reference_id = d[side]
            target, parent, relation = None,None,'UNKNOWN'
            if low is not None:
                high = reference_id >> 20
                options = [v for h in range(high-1,high+2) for v in [(h<<20)+low]
                           if 0<=v<2**32 and -(1<<19)<=v-reference_id<1<<19]
                target, = options
                relation = 'covered'
                if target>d[other]:
                    parent, = [rows[j]['source'] for j in range(seen,k)
                               if sides[j]==other and rows[j]['after'][other]==target]
                    edges.append([parent,index])
                    relation = 'additional'
            expected = dict(issue=rows[k]['issue'],source=index,side=side,group=g,
                            command=rows[k]['after'][side],reference=reference_id,
                            low=low,sample=sample,target=target,guaranteed=d[other],
                            relation=relation,parent=parent,
                            action='before_any_input_read' if parent is not None else None)
            need(wire_equal(fields[k],expected),'producer, target or publication bound')
        seen += len(members)
    return edges


def check(real,spec,receipt,cfg,observed):
    """Check a conditional result against this artifact without invoking its producer."""
    try:
        from .rv_mixed_completion import decode
        samples = receipt['sampling']
        original = receipt['staged']
        need(check_samples(real,spec,receipt,cfg,samples)=='MATCHED','sampling')
        case = decode(real,spec,receipt['shadow'],cfg)
        need(wire_equal(case,original['case']) and original['status']=='VALID_UNDER_CONTRACT'
             and original['terminals']==1 and original['weak'] is None
             and wire_equal(original['cut_sizes'],[1]*len(case['groups'])),'unrestricted baseline')
        fixed = dict(terminals=1, distinct_outputs=1, status='VALID_UNDER_CONTRACT',
                     reason=None, weak=None, credit_at_publish=False, publication_history=False,
                     max_states=100000, max_transitions=1000000, seconds_limit=30)
        baseline = reference(case, [], 'read')
        baseline.pop('first_publishers')
        numbers = {**fixed, **baseline}
        need(wire_equal({k:original[k] for k in numbers},numbers),'unrestricted state counts')
        entity = digest(samples)
        conditions = ['same_subject_and_period','ordered_unit_publications','accepted_intact',
                      'no_external_producers','normal_enabled_data_commands','full_prefix_drain',
                      'own_reference_at_group_entry','publication_models_completion',
                      'first_input_read_models_execution']
        header = {k:v for k,v in observed.items() if k not in ('scenarios','runs')}
        need(wire_equal(header,dict(entity=entity,conditions=conditions,original=digest(original),
                                    real='UNKNOWN',execution_allowed=False)),'study identity')
        need(set(observed['scenarios'])==set(MODES),'scenario set')
        expected = {}
        for mode in MODES:
            row = observed['scenarios'][mode]
            edges = _verify_fields(mode,receipt,row)
            key = digest([entity,edges]) if edges else None
            need(wire_equal(row,dict(id=digest([entity,conditions,mode,row['fields']]),
                 fields=row['fields'],edges=edges if mode!='unknown' else None,run=key,
                 basis='UNKNOWN' if mode=='unknown' else ('constrained' if edges else 'original'))),
                 'scenario scope or edges')
            if edges:
                expected[key] = edges
        need(set(observed['runs'])==set(expected),'staged reuse')
        truncated = False
        for key,edges in expected.items():
            results = observed['runs'][key]
            need(set(results)=={'read','publish'},'missing gate')
            for b,result in results.items():
                if result['status']=='BOUNDED':
                    truncated = True
                    continue
                need(wire_equal({k:result[k] for k in fixed},fixed) and result['exhaustive'] is True and
                     result['deadlock'] is False and result['boundary']==b and result['witnesses']
                     and wire_equal(result['edges'],edges),'incomplete conditional model')
                ref = reference(case,edges,b,result['witnesses'])
                need(wire_equal({k:result[k] for k in ref},ref),'independent action sets')
                for k in ('source_values','writes','consumers','cut_sizes','reuse','atomic'):
                    need(wire_equal(result[k],original[k]),'changed cut or original values')
        return 'BOUNDED' if truncated else 'MATCHED'
    except TimeoutError:
        return 'BOUNDED'
    except (KeyError, AttributeError, TypeError, IndexError, ValueError, RecursionError):
        return 'INVALID'


class _VerifiedInputs:
    """Invocation-local commitment. Never deserialize one from a preview."""

    def __init__(self, receipt, comparison, options, checked):
        need([digest(row) for row in [receipt] + comparison['trials']] == checked,
             'changed entity after verification')
        self._expected = digest([receipt, comparison, options])

    def matches(self, receipt, comparison, options):
        return self._expected == digest([receipt, comparison, options])


def check_choice(receipt, comparison, options, result, *, _verified=None):
    """A bare receipt cannot authenticate its own history.

    Offline replay must first validate the input graph, search and each entity
    independently. Only the live compiler holds the original commitments.
    """
    try:
        if type(_verified) is _VerifiedInputs and _verified.matches(receipt, comparison, options):
            return _audit_choice(receipt, comparison, options, result)
    except (ValueError, TypeError, RecursionError):
        pass
    return 'INVALID'


def _audit_choice(receipt, comparison, options, result):
    """Audit decision after checking each entity and M38 search independently.

    Compute geometry from actual allocation owners. Compare edge sets rather
    than field magnitudes or the number of explored interleavings.
    """
    from .rv_issue_samples import validate
    from .rv_address_feedback_check import contacts
    from .rv_mixed_check import reject_permissions
    try:
        validate(options)
        reject_permissions(result)
        header = dict(request=options,plan=receipt['plan_digest'],real='retain_native',
                      domain='synthetic_test',execution_allowed=False)
        need(comparison['selected']=='baseline','non-neutral prior choice')
        trials = comparison['trials']
        if 'sampling' not in receipt:
            need(not trials and not receipt['shadow']['rebound_plan'].get('load_tr')
                 and wire_equal(result,dict(header,reason='outside_sampled_v2',selected='baseline')),
                 'wrong control fallback')
            return 'MATCHED'
        base = receipt['shadow']['actual_addresses']
        entities = [receipt]+trials
        for r in entities:
            bind = r['sampling']
            entity = r['shadow']
            need(r['plan_digest']==bind['plan']==header['plan']
                 and bind['rebound']==digest(entity['rebound_plan'])
                 and bind['layout']==digest(entity['schedule_after_address'])
                 and bind['text']==digest(entity['schedule_source'])
                 and r['conditional']['entity']==digest(bind)
                 and r['conditional']['original']==digest(r['staged']),
                 'inconsistent materialization')
        records = result['scenarios']
        need(set(records)==set(MODES),'scenario cardinality')
        index = reason = None
        for name,record in records.items():
            costs, addresses, edges, keys, fit = [],[],[],[],[]
            need(set(record)=={'layouts','policies','frontier'}
                 and len(record['layouts'])==len(entities), 'missing placement')
            for i,r in enumerate(entities):
                s = r['shadow']
                need(r['plan_digest']==header['plan'] and r['conditional_check']=='MATCHED'
                     and r['status']=='OBSERVED', 'unverified receipt')
                p = s['native_problem']
                pairs,adds = contacts(s['allocated_facts'],s['rebound_plan'])
                x = s['actual_addresses']
                z = [v//p['bank_size'] for v in x]
                high = max(v+b['size'] for v,b in zip(x,p['buffers']))
                costs.append([sum(any(x[d]//b==x[a]//b for a in operands)
                                  for d,*operands in pairs) for b in (8192,p['bank_size'])] + [
                    sum((z[i]==z[j])+(z[i]==z[k])+(z[j]==z[k]) for i,j,k in adds),
                    sum(b['size'] for b in p['buffers']),high,
                    sum(x[j]!=base[j] for j in range(len(base)))])
                addresses.append(x)
                keys.append(digest(s['schedule_after_address']))
                if options['max_end'] is None or high<=options['max_end']:
                    fit.append(i)
                scenario = r['conditional']['scenarios'][name]
                extra = scenario['edges']
                edges.append(set(tuple(e) for e in extra) if extra is not None else None)
                ordered,free = [],[]
                if extra is not None:
                    for g,seq in enumerate(r['measured']['order']):
                        if len(seq)==2:
                            (ordered if any(t in seq for _,t in extra) else free).append(g)
                expected = dict(layout=keys[i],text=digest(s['schedule_source']),
                    scenario=scenario['id'],positions=x,edges=extra,restricted=ordered,
                    unordered=free,costs=costs[i],live=r['measured']['active'],fits=i in fit)
                need(wire_equal(record['layouts'][i],expected),'entity or score')
            need(0 in fit and len(set(keys))==len(keys),'reference infeasible or reused')
            equal = [j for j in fit if edges[j]==edges[0]]
            frontier = []
            for j in equal:
                if not any(max(a-b for a,b in zip(costs[k],costs[j]))<=0
                           and sum(costs[k])<sum(costs[j]) for k in equal):
                    frontier.append(keys[j])
            need(record['frontier']==frontier,'pareto')
            need(set(record['policies'])=={'geometry','dependency'},'policy set')
            for policy,decision in record['policies'].items():
                winner = 0
                why = 'unresolved'
                if edges[0] is not None:
                    if policy=='geometry':
                        for j in equal:
                            if (costs[j],addresses[j])<(costs[winner],addresses[winner]):
                                winner = j
                        why = 'geometry_at_equal_edges' if winner else 'retain_geometry'
                    else:
                        for j in fit:
                            if edges[j]-edges[0] or edges[j]==edges[0]:
                                continue
                            if (len(edges[j]),costs[j],addresses[j]) < (
                                    len(edges[winner]),costs[winner],addresses[winner]):
                                winner = j
                        why = 'strict_edge_reduction' if winner else 'no_strict_edge_reduction'
                need(wire_equal(decision,dict(layout=keys[winner],reason=why)),'winner')
                if policy==options['policy'] and name==options['mode']:
                    index,reason = winner,why
        need(index is not None and wire_equal(result,dict(header,scenarios=records,
            selected=index-1 if index else 'baseline',reason=reason,
            chosen=records[options['mode']]['layouts'][index])), 'decision binding')
        return 'MATCHED'
    except (KeyError, AttributeError, TypeError, IndexError, ValueError, RecursionError):
        return 'INVALID'


def check_intervals(receipt, report):
    """Use actual wait cuts, allocation owners and descriptor readers."""
    from .rv_issue_samples import WRITES, SUBJECT
    try:
        s = receipt['shadow']
        facts = s['allocated_facts']
        samples = receipt['sampling']
        prior, end, windows = None, 0, []
        for wait, group in zip(s['C_check']['waits'], receipt['staged']['case']['groups']):
            start, end = end, wait['after_nodes']
            marker = wait['event_id']
            need(end-start == len(group), 'prefix')
            if len(group) == 2:
                first, second = samples['samples'][start:end]
                need(first['side'] == 1 and second['side'] == 0, 'direction')
                a, b = first['before']
                defs = [[d['key'] for d in receipt['physical']['generations']
                         if d['task'] == name] for name in facts['source_tasks'][start:end]]
                windows.append(dict(prior=prior, events=list(range(marker-4, marker+1)),
                    sources=group, generations=defs, domain='synthetic_test', before=[a,b],
                    if_accepted=[a,b+1], current_target=b+1, stable_target=b,
                    real_mode='UNKNOWN', real_entry='UNKNOWN'))
            prior = marker
        return wire_equal(report, dict(version='issue-intervals-v1', points=digest(samples),
            windows=windows, required_identity=list(SUBJECT),
            losses={k:list(v) for k,v in WRITES.items()},
            checker=['disabled','success','abort'], storer=['bound_disjoint','unknown_target'],
            guards=['drained_prefix','same_subject','normal_copy','preserved_command',
                    'exclusive_writers','no_reset','same_completion_period'], execution_allowed=False))
    except (TypeError, KeyError, IndexError, AttributeError, ValueError, RecursionError):
        return False
