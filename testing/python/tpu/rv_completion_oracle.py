# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent SMALL synthetic execution oracle, no compiler/checker imports.

Enumerates host-event/completion interleavings. Each task atomically reads and
writes at completion, in ANY enabled completion order, not issue order. This is
a deliberately explicit test model (exact uniform per-lane cells and config
capture-or-read-at-completion), not a hardware simulator or general proof.
"""
from copy import deepcopy
from itertools import product


def enumerate_completions(program, plan, *, capture, coverage, credit, max_states=30000, _tile_keys=None):
    tasks = {t['name']: t for t in program['tasks']}
    if len(tasks) > 6 or type(max_states) is not int or not 1 <= max_states <= 100000:
        return {'status': 'BOUNDED', 'reason': 'oracle_budget', 'states': 0, 'completion_orders': []}
    def cells(a):
        return list(product(*(range(lo, hi) for lo, hi in a['region'])))
    expected, logical = {}, {}
    for n, t in tasks.items():
        for i, a in enumerate(t['accesses']):
            for cell in cells(a):
                if a['mode'] & 1:
                    expected[n, i, cell] = logical.get((a['storage'], cell), ('external', a['storage']) if a['space'] == 'GMEM' else None)
        for a in t['accesses']:
            if a['mode'] & 2:
                for cell in cells(a): logical[a['storage'], cell] = ('task', n)

    def key(n, i, a, cell):
        alloc = plan['allocations'][plan['bindings'][n][i]]
        if a['space'] == 'GMEM': return ('GMEM', a['storage'], cell)
        if _tile_keys is not None:
            # Abstract whole-tile coordinates; never bytes/element or lane mapping.
            return ('LMEM_tile', _tile_keys[n, i], cell)
        native = alloc['native']
        if len(a['region']) != 1 or a['region'][0][0] != 0:
            raise ValueError('oracle requires one-dimensional zero-based full region')
        size = len(cells(a))
        if native['bytes_per_lane'] % size: raise ValueError('nonuniform synthetic cells')
        return ('LMEM', native['address'] + cell[0] * (native['bytes_per_lane'] // size))

    initial = {}
    for n, t in tasks.items():
        for i, a in enumerate(t['accesses']):
            if a['space'] == 'GMEM':
                for cell in cells(a): initial[key(n, i, a, cell)] = ('external', a['storage'])
    result = {'status': 'SAFE_IN_ENUMERATED_MODEL', 'states': 0, 'completion_orders': [], 'counterexample': None,
              'model': 'atomic completion reads/writes; arbitrary completion interleavings; exact per-lane scalar cells',
              'limit': max_states}
    if _tile_keys is not None:
        result['model'] = 'atomic full-tile completion; source-bound abstract tile cells; native non-overlap checked separately'
        result['physical_element_mapping'] = 'NOT_MODELED'
    orders, seen = set(), set()
    events = plan['events']

    def visit(pc, pending, completed, memory, config, snapshots, issued, trace):
        signature = repr((pc, tuple(pending), tuple(completed), sorted(memory.items(), key=repr),
                          sorted(config.items()), sorted(snapshots.items()), tuple(issued)))
        if signature in seen: return
        if result['states'] >= max_states:
            result['status'] = 'BOUNDED'
            return
        seen.add(signature); result['states'] += 1
        def fail(rule):
            if result['counterexample'] is None:
                result['counterexample'] = {'rule': rule, 'trace': trace}
            result['status'] = 'COUNTEREXAMPLE'
        if pc == len(events) and not pending:
            orders.add(tuple(completed)); return
        # Device completions branch independently of the host's next event.
        for n in pending:
            mem = dict(memory)
            t = tasks[n]
            group = t['source'].get('numerical_order_group')
            if group:
                predecessors = [m for m in tasks if list(tasks).index(m) < list(tasks).index(n)
                                and tasks[m]['source'].get('numerical_order_group') == group]
                if not set(predecessors) <= set(completed):
                    fail('numerical_completion_order:' + n); return
            for s in t['states']:
                observed = snapshots[n].get(s['storage']) if capture else config.get(s['storage'])
                if s['mode'] & 1 and observed != n:
                    fail('configuration_changed_before_completion:' + n); return
            for i, a in enumerate(t['accesses']):
                if a['mode'] & 1:
                    for cell in cells(a):
                        if mem.get(key(n, i, a, cell)) != expected[n, i, cell]:
                            fail('wrong_read_at_completion:' + n); return
            for i, a in enumerate(t['accesses']):
                if a['mode'] & 2:
                    for cell in cells(a): mem[key(n, i, a, cell)] = ('task', n)
            visit(pc, [x for x in pending if x != n], completed + [n], mem, config, snapshots, issued, trace + ['complete ' + n])
            if result['status'] in ('COUNTEREXAMPLE', 'BOUNDED'): return
        if pc == len(events):
            fail('host_end_without_drain'); return
        event = events[pc]; kind = event['kind']
        if kind == 'configure':
            cfg = dict(config)
            for s in tasks[event['task']]['states']:
                if s['mode'] & 2: cfg[s['storage']] = event['task']
            visit(pc + 1, pending, completed, memory, cfg, snapshots, issued, trace + ['configure ' + event['task']])
        elif kind == 'issue':
            n = event['task']
            if n in issued: fail('duplicate_issue'); return
            if len(pending) >= credit: fail('command_credit'); return
            snaps = deepcopy(snapshots); snaps[n] = dict(config)
            visit(pc + 1, pending + [n], completed, memory, config, snaps, issued + [n], trace + ['issue ' + n])
        elif kind == 'wait':
            covers = set(event['covers'])
            if not covers <= set(issued): fail('wait_unissued'); return
            if coverage == 'all_prior_tasks' and covers != set(issued): fail('global_wait_coverage'); return
            if covers <= set(completed):
                visit(pc + 1, pending, completed, memory, config, snapshots, issued, trace + ['wait ' + str(event['covers'])])
        else:
            raise ValueError('unsupported oracle event:' + kind)
    visit(0, [], [], initial, {}, {}, [], [])
    result['completion_orders'] = [list(x) for x in sorted(orders)]
    return result


def enumerate_full_tiles(program, plan, facts, problem, addresses, slot_to_owner, limits, *, capture, credit, max_states=30000):
    """Finite 2D adaptation, using observed owners and checked reservations.

    This independent test adapter preserves original task/value identities and
    all config states. It does not reinterpret bytes_per_lane as tensor bytes.
    """
    from tilelang.engine.rv_shadow_check import check_addresses
    from tilelang.engine.rv_mapping_types import wire_equal
    checked=check_addresses(problem,addresses,facts,slot_to_owner,limits)
    if checked['status']=='INVALID':
        return {'status':'INVALID_ADAPTER','reason':checked,'states':0}
    keys={};by_name=dict(zip(facts['source_tasks'],facts['operations']))
    try:
        if set(by_name)!={t['name'] for t in program['tasks']}:raise ValueError('source task coverage')
        for t in program['tasks']:
            op=by_name[t['name']]
            for i,(access,actual) in enumerate(zip(t['accesses'],op['accesses'])):
                if (access['space']!=actual['space'] or access['mode']!=actual['mode'] or
                    not wire_equal(access['region'],actual['region'])):raise ValueError('actual tile/source region mismatch')
                if actual['space']=='LMEM':
                    n=plan['allocations'][plan['bindings'][t['name']][i]]['native']
                    if n['address']!=addresses[actual['owner']]:raise ValueError('actual slot binding mismatch')
                    keys[t['name'],i]=actual['owner']
        result=enumerate_completions(program,plan,capture=capture,coverage='all_prior_tasks',credit=credit,
                                     max_states=max_states,_tile_keys=keys)
        result['adapter']='whole-full-tile/checked-native-slot-v1'
        result['assumptions']=['atomic read/write at completion','arbitrary completion interleavings',
                               'explicit synthetic configuration capture='+str(capture),
                               'wait blocks until covered tasks complete','no real SDK wait mapping']
        return result
    except (KeyError,TypeError,ValueError) as exc:
        return {'status':'INVALID_ADAPTER','reason':str(exc),'states':0}
