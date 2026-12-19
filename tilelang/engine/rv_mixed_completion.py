# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent bounded interleaving oracle for an explicit synthetic tile model.

No planner, plan verifier, scheduling checker or code generator is imported.
One formal coordinate ranges over the *whole* tile. Memory keys are physical
slot bases or parameter/region pairs, never a lane packing approximation.
"""
from collections import deque
from itertools import permutations
from math import prod
from time import monotonic

from .rv_contracts import digest
from .rv_mapping_types import wire_equal


ISSUE, CONFIG, FREE, R0, R1, S0, S1, VALUE, WRITE, PUB, TARGET, DEVICE, HOST, CREDIT = (
    1 << i for i in range(14))
READ, RELEASE = (R0, R1), (S0, S1)
RELAX = {'source': S0 | S1, 'visible': DEVICE, 'target': TARGET, 'host': HOST,
         'credit': CREDIT, 'configuration': FREE}
FIELDS = {'load': {'GR32', 'TR9'}, 'store': {'TR8', 'GR32'},
          'add': {'TR8', 'TR9', 'TR10', 'CFG:satu', 'CFG:round_mode'}}
VALID = 'VALID_UNDER_CONTRACT'


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _reference(case):
    """Read before redefining, in original program order. Keep every use."""
    logical, uses, nodes, outputs = {}, [], [], []
    for i, op in enumerate(case['source']):
        inputs = []
        for pos, key in enumerate(op['reads']):
            if key.startswith('G'):
                token = ('input', key)
            else:
                token = logical[key]
            inputs.append(token)
            uses.append([token[0], i, pos])
        expr = (['fp16_add', i, *[x[1] for x in inputs], 'round=0', 'satu=0,false']
                if op['kind'] == 'add' else ['copy', i, inputs[0][1]])
        token = (i, digest(expr))
        nodes.append({'arguments': inputs, 'expression': expr, 'value': token[1]})
        logical[op['dest']] = token
        if op['kind'] == 'store':
            outputs.append([i, op['dest'], token[1]])
    return nodes, uses, outputs


def _validate(c, *, retained=None):
    n = len(c['source'])
    ops = c['issued']
    _require(0 < n <= 32 and len(ops) == n, 'task count')
    _require(c['profile'] in ('P0', 'P1', 'P2') and type(c['credits']) is int
             and c['credits'] in (1, 2), 'scenario')
    _require(set(c['limits']) == {'dma', 'arithmetic'} and all(
        type(k) is int and 1 <= k <= c['credits'] for k in c['limits'].values()), 'class budget')
    prefix = []
    _require(len(c['groups']) == len(c['prefixes']), 'missing wait')
    for group, prior in zip(c['groups'], c['prefixes']):
        _require(0 < len(group) <= 2 and all(type(i) is int for i in group), 'group')
        prefix.extend(group)
        _require(wire_equal(prefix, prior), 'wait prefix')
    _require(sorted(prefix) == list(range(n)), 'missing or duplicate task or drain')
    stores = []
    for i, (orig, op) in enumerate(zip(c['source'], ops)):
        kind = orig['kind']
        _require(kind == op['kind'] and orig['name'] == op['name']
                 and len(orig['reads']) == len(op['reads']) == (2 if kind == 'add' else 1),
                 'operation or source identity')
        expected = FIELDS[kind]
        if 'descriptor_pool' in c:
            from .rv_descriptor_check import spare
            reg = spare(c['descriptor_pool'])
            _require(c['profile'] == 'P0', 'nonconservative descriptor model')
            paired = any(len(g)==2 and g[0]==i and ops[g[1]]['kind']=='add' for g in c['groups'])
            if (paired or i == retained) and kind == 'load' and reg:
                expected = {'GR32', 'TR'+str(reg)}
                _require(op['fields']['TR'+str(reg)][0] == str(reg), 'load register value')
        _require(set(op['fields']) == expected, 'partial configuration')
        if kind == 'add':
            _require(wire_equal(op['fields']['CFG:satu'], ['0', 'false']) and
                     wire_equal(op['fields']['CFG:round_mode'], ['0']), 'numeric mode')
        if kind == 'store':
            stores.append(i)
            _require(orig['dest'] == op['dest'], 'GMEM write')
    _require([i for i in prefix if ops[i]['kind'] == 'store'] == stores, 'writeback order')


def _atomic(case):
    """Cross-check by eager execution of every permutation within a drained group."""
    env, oracle, ways = {}, {}, 1
    for t in case['source']:
        inputs = [oracle.get(loc, loc) for loc in t['reads']]
        result = (t['name'], *inputs)
        oracle[t['name']] = result
        oracle[t['dest']] = result
    for group in case['groups']:
        ends = []
        for order in permutations(group):
            image = dict(env)
            for i in order:
                t = case['issued'][i]
                result = (t['name'], *[image.get(loc, loc) for loc in t['reads']])
                if result != oracle[t['name']]:
                    return {'status': 'INVALID', 'order': list(order)}
                image[t['dest']] = result
            ends.append(image)
        if any(x != ends[0] for x in ends):
            return {'status': 'UNKNOWN'}
        ways *= len(ends)
        env = ends[0]
    return {'status': 'ATOMIC_FULL_DRAIN_ONLY', 'permutations': ways}


def _actions(mask, kind, early, waiting, coupled):
    # No FIFO or issue-return constraint on the data reads.
    if not mask & CONFIG:
        yield CONFIG, 'last_configuration_read'
    elif not mask & FREE and (early or waiting and mask & PUB):
        yield FREE, 'configuration_reusable'
    for i in range(2 if kind == 'add' else 1):
        if not mask & READ[i]:
            yield READ[i], 'read'+str(i)
        elif not mask & RELEASE[i]:
            yield RELEASE[i], 'release'+str(i)
    if not mask & VALUE:
        if mask & R0 and (kind != 'add' or mask & R1):
            yield VALUE, 'produce'
    elif not mask & WRITE:
        yield WRITE, 'write'
    elif not mask & PUB:
        if mask & CONFIG:
            yield PUB | (CREDIT if coupled else 0), 'publish'
    else:
        for flag, name in ((TARGET, 'target_reusable'), (DEVICE, 'device_visible'),
                           (HOST, 'synthetic_host_visible'), (CREDIT, 'return_credit')):
            if not mask & flag and (flag != HOST or kind == 'store'):
                yield flag, name


TR_READ, TR_FREE = 1 << 14, 1 << 15


def _explore(c, weak, coupled, history, max_states, max_edges, seconds, *,
             postpone=None, tr_only=(), gate=None, prepare=False, direction=None):
    # Directed tests use the same enabled edges as exhaustive exploration.
    steps = []
    start = monotonic()
    ref, uses, outputs = _reference(c)
    ops, profile = c['issued'], c['profile']
    n = len(ops)
    early = [profile == 'P2' or profile == 'P1' and t['kind'] != 'add' for t in ops]
    classes = ['arithmetic' if t['kind'] == 'add' else 'dma' for t in ops]
    full = [(ISSUE | CONFIG | FREE | R0 | S0 | VALUE | WRITE | PUB | TARGET | DEVICE | CREDIT
             | ((R1 | S1) if t['kind'] == 'add' else 0)
             | (HOST if t['kind'] == 'store' else 0)) for t in ops]
    for i in tr_only:
        full[i] |= TR_READ | TR_FREE
    locations = sorted({k for t in ops for k in [*t['reads'], t['dest']]})
    dst = [locations.index(t['dest']) for t in ops]
    src = [[locations.index(k) for k in t['reads']] for t in ops]
    users = [[(i, j) for i, reads in enumerate(src) for j, loc in enumerate(reads)
              if loc == k] for k in range(len(locations))]
    host, last, overwrites, overlaps, entered, group_of = [], {}, {}, [], {}, {}
    for g, group in enumerate(c['groups']):
        config = group
        scoped = False
        if direction is not None and len(group) == 2:
            reverse, scoped = direction
            config = group[::-1] if reverse else group
        for i in config:
            group_of[i] = g
            overwrites[i] = [(field, last[field]) for field in ops[i]['fields'] if field in last]
            for field in ops[i]['fields']:
                last[field] = i
            if prepare:
                host.append(('configure', i))
            else:
                host.extend([('configure', i), ('submit', i), ('return', i)])
        if prepare:
            # Scope boundaries consume host steps only. Neither returns a
            # credit nor implies that execution samples a snapshot.
            if scoped:
                host.append(('parallel_open', g))
            for i in group:
                host.extend([('submit', i), ('return', i)])
            if scoped:
                host.append(('parallel_close', g))
        for i in group:
            entered[i] = len(host)
        host.extend([('enter_wait', g), ('leave_wait', g)])
        if len(group) == 2:
            i, j = group
            overlaps.append(dict(group=g, earlier=i, later=j,
                direction=ops[i]['kind']+'->'+ops[j]['kind'],
                fields=sorted(set(ops[i]['fields']) & set(ops[j]['fields'])),
                slots=sorted({locations[k] for k in set(src[i]+[dst[i]]) & set(src[j]+[dst[j]])}),
                latest_read=('TR9_only_at_issue_return' if i in tr_only else
                             'issue_return' if early[i] else 'group_wait'),
                required='before_next_overwrite', credits=[classes[i], classes[j]],
                scope='synthetic_test', real='UNKNOWN'))
    host.append(('wrapper', -1))
    # pc fixes every configuration generation and its value. Any incorrect
    # read terminates the branch immediately, so a set read bit uniquely
    # determines its token. A memory cell stores its last writer, even across waits.
    initial = (0, (0,)*n, (-1,)*len(locations), ())
    parents = {initial: None}
    todo = deque([initial])
    transitions = terminals = 0
    exits = [set() for _ in c['groups']]
    orders = [set() for _ in c['groups']]
    final_orders, final_images = set(), set()
    relaxed = RELAX.get(weak, 0)
    keep = history or bool(weak)
    cache = {}

    # A gate is an experimental execution boundary. It never orders host
    # submissions, register reads or lease returns. Record the first legal
    # prefix reaching each observed boundary, before filtering transitions.
    incoming = {}
    probes = {}
    if gate is not None:
        for parent, child in gate[1]:
            incoming.setdefault(child, []).append(parent)

    def finish(status, reason=None, detail=None):
        # Products only across proven singleton cuts, never on weakened waits.
        unique_cuts = all(len(x) == 1 for x in exits)
        count = (len(final_orders) if keep else prod(map(len, orders)) if unique_cuts else None)
        result = dict(status=status, reason=reason, states=len(parents), transitions=transitions,
                      terminals=terminals, distinct_outputs=len(final_images),
                      completion_orders=count if status == VALID else None,
                      cut_sizes=list(map(len, exits)), reuse=overlaps, consumers=uses,
                      source_values=ref, writes=outputs, atomic=_atomic(c),
                      max_states=max_states, max_transitions=max_edges, seconds_limit=seconds,
                      publication_history=keep, weak=weak, credit_at_publish=coupled)
        if gate is not None:
            result.update(boundary=gate[0], edges=gate[1], witnesses=list(probes.values()),
                          first_publishers=[sorted(x) for x in orders],
                          deadlock=reason=='deadlock', exhaustive=status==VALID and unique_cuts)
        if postpone is not None:
            result.update(route=steps, postponed=list(postpone), exhaustive=False,
                          final_masks=list(masks), final_pc=pc, final_memory=list(memory))
        if reason:
            chain, cur = [], state
            while parents[cur] is not None:
                cur, step = parents[cur]
                chain.append(step)
            result.update(prefix=list(reversed(chain)), detail=detail, pc=pc)
        return result

    while todo:
        state = todo.popleft()
        pc, masks, memory, published = state
        if monotonic()-start > seconds:
            return finish('BOUNDED', 'time')
        if pc == len(host):
            terminals += 1
            final_images.add(tuple(memory[dst[i]] for i, _, _ in outputs))
            final_orders.add(published)
            continue
        action, i = host[pc]
        possible = []
        ok = True
        updated = masks
        if action == 'configure':
            conflict = [(key,j) for key,j in overwrites[i] if not masks[j] &
                        (TR_FREE if j in tr_only and key == 'TR9' else FREE)]
            if conflict:
                return finish('INVALID', 'configuration_live', [i, conflict, 'expected free',
                              [(j,masks[j]) for _,j in conflict]])
        elif action == 'submit':
            used = [j for j, m in enumerate(masks) if m and not m & CREDIT]
            if (len(used) >= c['credits'] or
                    sum(classes[j] == classes[i] for j in used) >= c['limits'][classes[i]]):
                return finish('INVALID', 'credit_unavailable', [i, used])
            updated = masks[:i]+(ISSUE,)+masks[i+1:]
        elif action == 'return':
            ok = (masks[i] & TR_FREE if i in tr_only else not early[i] or masks[i] & FREE)
        elif action == 'leave_wait':
            ok = all(masks[j] & ~relaxed == full[j] & ~relaxed for j in c['prefixes'][i])
            if ok:
                exits[i].add((masks, memory))
        elif action == 'wrapper' and list(masks) != full:
            return finish('INVALID', 'undrained_exit',
                          [[j, m, full[j]] for j, m in enumerate(masks) if m != full[j]])
        if ok:
            possible.append(((pc+1, updated, memory, published), [action, i]))
        for j, m in enumerate(masks):
            if not m or m == full[j]:
                continue
            key = (m, ops[j]['kind'], early[j], pc > entered[j], coupled)
            if key not in cache:
                cache[key] = list(_actions(*key))
            actions = cache[key]
            if j in tr_only and not m & TR_FREE:
                actions = actions + ([(TR_FREE, 'TR_reusable')] if m & TR_READ
                                     else [(TR_READ, 'last_TR_read')])
                actions = [(f, a) for f, a in actions if not f & PUB or m & TR_READ]
            for flag, label in actions:
                if j in incoming and (flag in READ or flag in (WRITE, PUB)):
                    missing = [k for k in incoming[j] if not masks[k] & PUB]
                    if missing:
                        blocked = (flag in READ if gate[0]=='read' else flag==PUB)
                        if (label,j) not in probes:
                            prefix, node = [], state
                            while parents[node] is not None:
                                node, step = parents[node]
                                prefix.append(step)
                            probes[label,j] = dict(prefix=prefix[::-1], action=[label,j],
                                                   missing=missing, blocked=blocked)
                        if blocked:
                            continue
                image, order = memory, published
                if flag in READ:
                    r = READ.index(flag)
                    k = src[j][r]
                    w = memory[k]
                    want = ref[j]['arguments'][r]
                    got = (w, ref[w]['value']) if w >= 0 else ('input', locations[k])
                    if want != got or (w >= 0 and not masks[w] & DEVICE):
                        return finish('INVALID', 'wrong_input' if want != got else 'invisible_input',
                                      [j, r, locations[k], want, got])
                elif flag == WRITE:
                    k = dst[j]
                    w = memory[k]
                    pending = [(t, r) for t, r in users[k]
                               if masks[t] and not masks[t] & RELEASE[r]]
                    if pending or (w >= 0 and not masks[w] & TARGET):
                        return finish('INVALID', 'slot_live', [j, locations[k], w, pending])
                    image = memory[:k]+(j,)+memory[k+1:]
                elif flag & PUB:
                    g = group_of[j]
                    if not any(masks[t] & PUB for t in c['groups'][g]):
                        orders[g].add(j)
                    if keep:
                        order += (j,)
                possible.append(((pc, masks[:j]+(m | flag,)+masks[j+1:], image, order), [label, j]))
        if not possible:
            return finish('INVALID', 'deadlock')
        if postpone is not None:
            choices = [(v, s) for v, s in possible if tuple(s) != postpone]
            if not choices:
                return finish('BLOCKED', 'postponed_edge_required', [action, i])
            # Device steps first, delaying only one particular return of rights.
            child, step = min(choices, key=lambda item: item[0][0])
            steps.append(dict(pc=pc, host=[action, i], masks=list(masks), memory=list(memory),
                              published=list(published), enabled=[s for _, s in possible],
                              taken=step))
            possible = [(child, step)]
        for child, step in possible:
            if transitions >= max_edges or (child not in parents and len(parents) >= max_states):
                return finish('BOUNDED', 'transitions' if transitions >= max_edges else 'states')
            transitions += 1
            if child not in parents:
                parents[child] = (state, step)
                todo.append(child)
    if postpone is not None:
        return finish('BOUNDED', 'one_path')
    return finish(VALID if terminals else 'INVALID', None if terminals else 'empty')


def explore(case, *, weaken=None, credit_at_publish=False, history=False,
            max_states=50000, max_transitions=500000, seconds=30):
    """Pure model tests only. No weak-wait override exists on the compiler path."""
    try:
        _validate(case)
        _require(weaken is None or weaken in RELAX, 'unknown relaxation')
        _require(1 <= max_states <= 100000 and 1 <= max_transitions <= 1000000
                 and 0 < seconds <= 30, 'budget')
        return _explore(case, weaken, credit_at_publish, history, max_states, max_transitions, seconds)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError) as exc:
        return {'status': 'INVALID', 'reason': str(exc)}


def serial_descriptor(case, original):
    """One outstanding task. Keep only the first original pair's load descriptor."""
    try:
        _validate(original)
        groups = original['groups']
        pair = next((g for g in groups if len(g) == 2), None)
        _require(pair and original['profile'] == 'P0' and original['credits'] == 2
                 and 'descriptor_pool' in original, 'original descriptor group')
        a, b = (original['issued'][i] for i in pair)
        _require(a['kind'] == 'load' and b['kind'] == 'add'
                 and a['dest'] not in b['reads'] + [b['dest']]
                 and not set(a['fields']).intersection(b['fields']), 'dependent descriptor')
        order = [[i] for group in groups for i in group]
        # Only later prefetch destinations change back to the serial ABI.
        # The event explorer does not itself consume shape, binding or byte metadata.
        from copy import deepcopy
        from .rv_descriptor_check import spare
        reg = spare(original['descriptor_pool'])
        _require(reg and wire_equal(original['shape'], [4, 32]), 'descriptor pool or shape')
        expected = deepcopy(original)
        issued = [g[0] for g in order]
        expected.update(groups=order, prefixes=[issued[:k+1] for k in range(len(issued))],
                        credits=1)
        for group in groups:
            if len(group) == 1 or group == pair:
                continue
            op = expected['issued'][group[0]]
            _require(op['kind'] == 'load' and original['issued'][group[1]]['kind'] == 'add',
                     'unsupported original pair')
            args = op['fields'].pop('TR'+str(reg))
            desc = op['descriptors'][1]
            _require(desc['register'] == 'TR'+str(reg) and wire_equal(desc['descriptor_args'], args),
                     'original load arguments')
            op['fields']['TR9'] = ['9', *args[1:]]
            desc.update(register='TR9', descriptor_args=op['fields']['TR9'][:])
        _require(wire_equal(case, expected), 'changed serial assignment or payload')
        _validate(case, retained=pair[0])
        return _explore(case, None, False, False, 100000, 1000000, 30, gate=('read', []))
    except (AttributeError, KeyError, TypeError, ValueError, IndexError, RecursionError) as exc:
        return dict(status='INVALID', reason=str(exc))


def gated(case, edges, boundary, *, max_states=100000, max_transitions=1000000, seconds=30,
          prepare=False):
    """Conditional experiment on top of the unchanged, strongly drained model."""
    try:
        _validate(case)
        _require(case['profile']=='P0' and boundary in ('read','publish'), 'gate scope')
        _require(type(prepare) is bool, 'configuration order')
        if prepare:
            pairs = [g for g in case['groups'] if len(g)==2]
            _require(len(pairs)==1, 'single prepared pair')
            a,b = (case['issued'][i] for i in pairs[0])
            _require(a['kind']=='load' and b['kind']=='add' and
                     not set(a['fields']).intersection(b['fields']) and
                     a['dest'] not in b['reads']+[b['dest']], 'prepared group conflict')
        groups = {i:g for g,seq in enumerate(case['groups']) for i in seq}
        _require(type(edges) is list and len(edges)<=32, 'edges')
        seen = set()
        for e in edges:
            _require(type(e) is list and len(e)==2 and all(type(i) is int for i in e)
                     and e[0]!=e[1] and groups[e[0]]==groups[e[1]]
                     and tuple(e) not in seen, 'invalid execution edge')
            seen.add(tuple(e))
        for value,cap in [(max_states,100000),(max_transitions,1000000),(seconds,30)]:
            _require(type(value) is int and 0<value<=cap, 'invalid gate budget')
        return _explore(case, None, False, False, max_states, max_transitions, seconds,
                        gate=(boundary,[e[:] for e in edges]), prepare=prepare)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError) as exc:
        return dict(status='INVALID', reason=str(exc))


def directional(case, edges, boundary, *, parallel, max_states=100000,
                max_transitions=1000000, seconds=30):
    """Single prepared pair. Keep configuration order even when issues reverse."""
    try:
        pair, = (g for g in case['groups'] if len(g)==2)
        a, b = pair
        ops = case['issued']
        reverse = ops[a]['kind']=='add'
        load, add = (b,a) if reverse else (a,b)
        _validate(case, retained=load)
        _require(type(parallel) is bool and case['profile']=='P0' and len(ops)==8
                 and case['credits']==2 and 'descriptor_pool' in case
                 and boundary in ('read', 'publish'), 'direction scope')
        x,y = ops[load],ops[add]
        _require(x['kind']=='load' and y['kind']=='add'
                 and not set(x['fields']).intersection(y['fields'])
                 and x['dest'] not in y['reads']+[y['dest']] and y['dest'] not in x['reads'],
                 'prepared pair conflict')
        _require(wire_equal(edges, []) or wire_equal(edges, [pair]), 'wrong parent or child')
        for value,cap in [(max_states,100000),(max_transitions,1000000),(seconds,30)]:
            _require(type(value) is int and 0<value<=cap, 'invalid direction budget')
        return _explore(case,None,False,False,max_states,max_transitions,seconds,
                        gate=(boundary,edges),prepare=True,direction=(reverse,parallel))
    except (AttributeError,IndexError,KeyError,TypeError,ValueError,RecursionError) as exc:
        return dict(status='INVALID',reason=str(exc))


def _tile(op, addresses, shape):
    access = op['accesses']
    kind = {('GMEM', 'LMEM'): 'load', ('LMEM', 'GMEM'): 'store',
            ('LMEM', 'LMEM', 'LMEM'): 'add'}[tuple(a['space'] for a in access)]
    add = kind == 'add'
    _require(op['operation'] == ('tl.tpu.add' if add else 'tl.tpu.copy')
             and wire_equal([a['mode'] for a in access], [2,1,1] if add else [1,2]), 'opcode')
    reads = []
    for a in access:
        region = a['region']
        _require(a['dtype'] == 'float16' and len(region) == 2 and
                 [hi-lo for lo,hi in region] == shape, 'nonuniform tile')
        if a['space'] == 'GMEM':
            key = 'G'+str(a['owner'])+str(region)
        else:
            _require(a['shape'] == shape and region == [[0,v] for v in shape], 'partial local')
            key = ('L'+str(addresses[a['owner']])) if addresses is not None else a['instance']
        if a['mode'] == 1:
            reads.append(key)
        else:
            dest = key
    return dict(kind=kind, reads=reads, dest=dest)


def decode(real, spec, shadow, cfg):
    """Run after the structural gate. Re-read C and IR, never its value-flow verdict."""
    from .rv_shadow_schedule_check import check_c
    from .rv_mixed_check import check_projection, reject_permissions
    from .rv_native_facts import read_assignment
    p, c, ctx = (spec[k] for k in ('program','contract','context'))
    reject_permissions(shadow)
    _require(shadow['real_backend_admission']=='UNKNOWN' and shadow['SDK_wait_binding']=='UNBOUND',
             'domain escalation')
    res = check_projection(real['lifecycle'], p, c, ctx)
    profile = cfg['scenario']
    if not wire_equal(cfg.get('descriptor_pool'),ctx.get('descriptor_pool')):
        raise ValueError('descriptor context substitution')
    facts = c['facts']
    _require(facts['configuration_capture_at_issue']['value'] is (profile == 'P2')
             and ('configuration_read_complete_on_issue_return' in facts) == (profile == 'P1')
             and cfg['credits'] == res['outstanding'], 'scenario substitution')
    caps = res.get('class_outstanding')
    _require(wire_equal([caps, res['budget'],res['reserved'],spec['placement']['budget']],
                        [cfg.get('class_limits'),cfg['budget'],cfg['reserved'],cfg['placement_budget']]),
             'resource substitution')
    wait = c['waits']['all']
    _require(wait['coverage'] == 'all_prior_tasks', 'coverage')
    for k in ('execution_complete','source_reusable','target_reusable',
              'configuration_reusable','target_visible_to'):
        f = wait['facts'].get(k, {})
        if f.get('status') != 'SYNTHETIC' or not wire_equal(
                f.get('value'), ['device','host'] if k == 'target_visible_to' else True):
            raise LookupError('missing synthetic wait right '+k)
    ref = shadow['storage_reference']
    actual = shadow['allocated_facts']
    q = shadow['rebound_plan']
    if 'descriptor_pool' in ctx or 'load_tr' in q:
        from .rv_descriptor_check import verify_bindings
        verify_bindings(p,q,c,ctx)
        _require(wire_equal(q.get('load_tr'),spec['plan'].get('load_tr')), 'changed descriptors')
    _require(wire_equal(q['events'],spec['plan']['events']) and
             wire_equal(q['bindings'],spec['plan']['bindings']) and
             q['program_digest']==digest(p), 'event/binding source')
    problem, addresses = read_assignment(shadow['schedule_after_address'], actual)
    _require(wire_equal(addresses,shadow['actual_addresses']) and
             wire_equal(problem,shadow['native_problem']), 'stale slots')
    intervals = sorted((a, a+item['size']) for a,item in zip(addresses,problem['buffers']))
    _require(all(x[1] <= y[0] for x,y in zip(intervals,intervals[1:])), 'slot overlap')
    analysis = shadow['schedule_analysis']
    names = actual['source_tasks']
    checked = check_c(analysis['lifecycle'], dict(source=shadow['schedule_source'],
        events=analysis['emission_events'], format='rv-copy-add-C-v1'), names, q, ref['shadow_source'],
        descriptor_pool=ctx.get('descriptor_pool'))
    _require(checked['status'] == VALID, 'actual C')
    source = ref['original_facts']['operations']
    tasks = real['lifecycle']['tasks']
    ids = {t['name']:i for i,t in enumerate(tasks)}
    _require(len(source) == len(ids) == len(tasks) == len(actual['operations']) == len(names)
             and set(names)==set(ids), 'source bijection')
    shape = next(a['shape'] for op in source for a in op['accesses'] if a['space']=='LMEM')
    original = [dict(_tile(op,None,shape),name=t['name']) for op,t in zip(source,tasks)]
    # Distinct external regions of one parameter must be disjoint. Repeated
    # reads of the same immutable tile are allowed. No in-place GMEM.
    externals = []
    for op in source:
        for a in op['accesses']:
            if a['space']=='GMEM':
                for other in externals:
                    if a['owner']==other['owner'] and all(
                            max(v[0],w[0]) < min(v[1],w[1])
                            for v,w in zip(a['region'],other['region'])):
                        _require(a['mode']==other['mode']==1 and a['region']==other['region'],
                                 'partial external alias')
                externals.append(a)
    issued = [None]*len(names)
    for k,name in enumerate(names):
        i = ids[name]
        t = analysis['lifecycle']['tasks'][k]
        obj = checked['observation']['instances'][t['name']]
        operands = actual['operations'][k]['accesses']
        _require(len(q['bindings'][name]) == len(operands) == len(obj['operands']),
                 'missing operand')
        for arg, binding, observed in zip(operands,q['bindings'][name],obj['operands']):
            alloc = q['allocations'][binding]
            if arg['space']=='LMEM':
                base = addresses[arg['owner']]
                _require(wire_equal(alloc['native']['address'],base) and
                         wire_equal(observed['native_address'],base), 'physical route')
            else:
                offset = 2*(arg['region'][0][0]*arg['shape'][1] + arg['region'][1][0])
                _require(observed['base']==arg['owner'] and observed['byte_offset']==offset,
                         'external route')
        regs = {}
        for conf in obj['configurations']:
            args = conf['args']
            fn = conf['name']
            key = (fn[4:].upper()+args[0] if fn in ('rvt_tr','rvt_gr')
                   else 'CFG:'+fn[len('rvt_cfg_'):])
            _require(key not in regs, 'duplicate register')
            regs[key] = args
        footprint = {x['storage'] for x in tasks[i]['states']}
        if name in q.get('load_tr', {}):
            footprint.remove('state:TR9')
            footprint.add('state:TR'+str(q['load_tr'][name]))
        _require({'state:'+key for key in regs} == footprint,
                 'configuration footprint')
        issued[i] = dict(_tile(actual['operations'][k],addresses,shape), name=name, fields=regs,
                         bindings=q['bindings'][name], generation=k, descriptors=obj['operands'])
    groups, prefixes, start = [], [], 0
    for marker in checked['waits']:
        end = marker['after_nodes']
        prefix = names[:end]
        event = q['events'][marker['event_id']]
        _require(event['rule']=='all' and event['coverage_model']=='all_prior_tasks' and
                 prefix == marker['covers'] == event['covers'],
                 'marker prefix')
        groups.append([ids[n] for n in names[start:end]])
        prefixes.append([ids[n] for n in prefix])
        start = end
    _require(start==len(names), 'final wait')
    return dict(profile=profile, shape=shape, credits=cfg['credits'], source=original,
                limits={k:(caps or {}).get('tensor_'+k,cfg['credits']) for k in ('dma','arithmetic')},
                issued=issued, groups=groups, prefixes=prefixes,
                **({'descriptor_pool':cfg['descriptor_pool']} if 'descriptor_pool' in cfg else {}))


def staged_check(real, spec, shadow, cfg):
    """Offline diagnostic only. Structural validation remains mandatory outside."""
    out = dict(domain='synthetic_test', real='UNKNOWN', execution_allowed=False)
    try:
        case = decode(real,spec,shadow,cfg)
        from copy import deepcopy
        out.update(case=deepcopy(case), inputs=digest([real['lifecycle'],real['allocation_use_index'],
                   spec,shadow,cfg]), **explore(case, max_states=100000, max_transitions=1000000))
    except LookupError as exc:
        out.update(status='UNKNOWN' if type(exc) is LookupError else 'INVALID', reason=str(exc))
    except (AttributeError, TypeError, ValueError, RecursionError, OverflowError) as exc:
        out.update(status='INVALID', reason=str(exc))
    return out


def directed(case, postpone, weaken=None, *, transcript=None):
    """One reproducible existence witness. Never a proof by exhaustion."""
    try:
        _validate(case)
        label, task = postpone
        _require(type(task) is int and 0 <= task < len(case['source'])
                 and label in ('release0', 'release1', 'target_reusable')
                 and (weaken is None or weaken in RELAX), 'invalid delay')
        report = _explore(case, weaken, False, True, 50000, 500000, 30,
                          postpone=(label, task))
        report['case_identity'] = digest(case)
        if transcript is not None:
            _require(wire_equal(report, transcript), 'altered path or state')
        return report
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError) as exc:
        return dict(status='INVALID', reason=str(exc), exhaustive=False)


def sensitivity(case, policy):
    """Counterfactuals on fixed V1 groups only. No effect on contract or admission."""
    from copy import deepcopy
    try:
        _validate(case)
        _require('descriptor_pool' not in case, 'V1 only')
        _require(policy in ('held', 'load_TR_return', 'virtual'), 'policy')
        c = deepcopy(case)
        c['profile'] = 'P0'
        conflicts = set()
        for group in c['groups']:
            if len(group) == 2:
                i, j = group
                op = c['issued'][i]
                if op['kind'] == 'load' and c['issued'][j]['kind'] == 'add':
                    conflicts.add(i)
                    if policy == 'virtual':
                        args = op['fields'].pop('TR9')
                        op['fields']['T*'] = ['*', *args[1:]]
        result = _explore(c, None, False, False, 50000, 500000, 30,
                          tr_only=conflicts if policy == 'load_TR_return' else ())
        return dict(result, counterfactual=policy, source=digest(case),
                    loads=sorted(conflicts), execution_allowed=False, real='UNKNOWN')
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError) as exc:
        return dict(status='INVALID', reason=str(exc))
