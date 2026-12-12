# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Bounded compiler-only asynchronous proposals; never applied to IR or C.

Whole-region value planning and reservation lists are deliberately separate
from the verifier's cell histories/event interpreter. Verification is performed
only on complete candidates. There is no real-target capability default here.
"""
from copy import deepcopy
from .rv_contracts import check_contract, digest, known, fact, returned_configuration
from .rv_lifecycle import original_plan
from .rv_resources import bounds, union_bytes
from .rv_plan_proposals import _Stop, _flow, _family, _events, synthetic_projection
from .rv_plan_verify import verify_plan
from .taskgraph import native_metadata, region_relation
from .rv_validation_boundary import validation_goal


class _Blocked(Exception):
    def __init__(self, reason, tasks=()):
        self.reason, self.tasks = reason, set(tasks)


class _Builder:
    """Producer state: issued != completed != reusable != dead logical value."""
    def __init__(self, program, baseline, contract, resource, policy, max_steps, goal):
        self.p, self.q, self.c, self.r = program, deepcopy(baseline), contract, resource
        self.policy, self.max_steps, self.steps = policy, max_steps, 0
        self.visibility_consumers = {'device'} if goal['scope']=='kernel' else {'device','host'}
        self.tasks = {t['name']: t for t in program['tasks']}
        self.names = list(self.tasks)
        self.reads, self.uses, self.writes = _flow(program)
        self.pred = {n: set() for n in self.names}
        self.completion_pred = {n: set() for n in self.names}
        for edge in baseline['dependencies']:
            local = program['objects'].get(edge['storage'], {}).get('space') == 'LMEM'
            if local and edge['kind'] in ('WAR', 'WAW'):
                continue  # Tentative renaming only; the independent checker decides.
            self.pred[edge['destination']].add(edge['source'])
            if edge['kind'] == 'numerical_order':
                self.completion_pred[edge['destination']].add(edge['source'])
        self.height = {}
        for n in reversed(self.names):
            self.height[n] = 1 + max((self.height[m] for m in self.height if n in self.pred[m]), default=0)
        self.capture = known(contract['facts'].get('configuration_capture_at_issue'), contract)
        self.families, self.object_family, self.slots = {}, {}, {}
        geometries = set()
        for key, obj in program['objects'].items():
            if obj['space'] != 'LMEM':
                continue
            native = obj['native']
            bad, gaps = native_metadata(native)
            if bad or gaps or native.get('envelope') != 'exact_full_all_lanes':
                raise _Stop('exact_native_geometry_unavailable:' + key)
            family = _family(obj)
            self.object_family[key] = family
            geometry = {k: native.get(k) for k in ('address', 'bytes_per_lane', 'alignment', 'lanes',
                         'layout', 'bank_bytes', 'bank_count', 'capacity_per_lane', 'padding')}
            if family in self.families and self.families[family] != geometry:
                raise _Stop('family_geometry_mismatch:' + family)
            self.families[family] = geometry
            self.slots[family, 0] = native['address']
            geometries.add(tuple(native.get(k) for k in ('lanes', 'layout', 'bank_bytes', 'bank_count')))
        if len(geometries) > 1:
            raise _Stop('incomparable_per_lane_geometry')
        for t in self.tasks.values():
            if any(s['mode'] != 3 for s in t['states']):
                raise _Stop('configuration_requires_nonlocal_definition:' + t['name'])
        self.rule_name = self._wait_rule()
        self.rule = self.c['waits'][self.rule_name]
        self.locations, self.rights, self.leases = {}, {}, []
        self.remaining = {v: set(cs) for v, cs in self.uses.items()}
        self.order, self.decisions = [], []
        self.q['events'] = []

    def _wait_rule(self):
        # A deliberately limited first producer: one admitted rule supplies all
        # rights. Partial/unknown rules remain inspectable by the verifier, but
        # this producer does not invent a composition of them.
        if any(known(self.c['facts'].get(k), self.c) is not True for k in ('asynchronous', 'effects_complete')):
            raise _Stop('complete_async_effect_contract_unavailable')
        if known(self.c['facts'].get('issue_order'), self.c) != 'submission_only':
            raise _Stop('issue_order_contract_unavailable')
        for t in self.tasks.values():
            if (known(self.c['operation_effects'].get(t['operation']), self.c) is not True or
                    known(self.c['instruction_classes'].get(t['operation']), self.c) != t['resource']):
                raise _Stop('operation_contract_unavailable:' + t['name'])
        for name, rule in sorted(self.c['waits'].items()):
            if (rule['coverage'] in ('explicit_prior_tasks', 'all_prior_tasks') and
                    all(t['resource'] in rule['classes'] for t in self.tasks.values()) and
                    all(known(rule['facts'].get(k), self.c) is True for k in
                        ('execution_complete', 'source_reusable', 'target_reusable', 'configuration_reusable')) and
                    set(known(rule['facts'].get('target_visible_to'), self.c) or ()) >= self.visibility_consumers):
                return name
        raise _Stop('wait_rights_or_granularity_unavailable')

    def tick(self):
        self.steps += 1
        if self.steps > self.max_steps:
            raise _Stop('analysis_step_budget_exhausted')

    def interval(self, location, slots=None):
        family, slot = location
        lo = (self.slots if slots is None else slots)[family, slot]
        return lo, lo + self.families[family]['bytes_per_lane']

    def overlap(self, x, y, slots):
        a, b = self.interval(x, slots), self.interval(y, slots)
        return a[0] < b[1] and b[0] < a[1]

    def active_intervals(self, locations=None, remaining=None, slots=None):
        loc = self.locations if locations is None else locations
        uses = self.remaining if remaining is None else remaining
        slots = self.slots if slots is None else slots
        intervals = [self.interval(loc[v], slots) for v in loc if uses.get(v)]
        for task, access, location in self.leases:
            s = self.rights[task]
            if location is not None and ((access['mode'] & 1 and s['source'] is not True) or
                    (access['mode'] & 2 and not (s['complete'] is True and s['target'] is True))):
                intervals.append(self.interval(location, slots))
        return intervals

    def fit(self, name, write_slot=None, *, load_destination=None):
        self.tick()
        t = self.tasks[name]
        numeric = [n for n in self.completion_pred[name] if self.rights.get(n, {}).get('complete') is not True]
        if numeric:
            raise _Blocked('original_numerical_order_completion', numeric)
        pending = [n for n, s in self.rights.items() if s['complete'] is not True]
        if len(pending) >= self.r['outstanding']:
            raise _Blocked('outstanding_command_credit', pending)
        cap = self.r.get('class_outstanding', {}).get(t['resource'])
        if cap is not None:
            same = [n for n in pending if self.tasks[n]['resource'] == t['resource']]
            if len(same) >= cap:
                raise _Blocked('class_command_credit', same)
        for n in self.order:
            if self.rights[n]['config'] is True:
                continue
            held = {s['storage'] for s in self.tasks[n]['states']}
            if load_destination and n == load_destination[0]:
                held = (held - {'state:TR9'}) | {'state:TR'+str(load_destination[1])}
            if {s['storage'] for s in t['states']} & held:
                raise _Blocked('configuration_in_flight', [n])
        # Whole-region read visibility, including GMEM producer/consumer pairs.
        for i, access in enumerate(t['accesses']):
            source = self.reads.get((name, i))
            if source is not None:
                if source[0] not in self.rights:
                    raise _Blocked('producer_not_issued')
                if 'device' not in self.rights[source[0]]['visible']:
                    raise _Blocked('input_result_not_visible', [source[0]])
        slots, locations = dict(self.slots), dict(self.locations)
        bindings, allocs, current = [], {}, []

        def address(family, k):
            if (family, k) not in slots:
                g = self.families[family]
                blocked = [tuple(r) for r in self.r['reserved']] + [self.interval(loc, slots) for loc in slots]
                lo = 0
                for a, b in sorted(blocked):
                    lo = (lo + g['alignment'] - 1) // g['alignment'] * g['alignment']
                    if lo + g['bytes_per_lane'] <= a:
                        break
                    lo = max(lo, b)
                lo = (lo + g['alignment'] - 1) // g['alignment'] * g['alignment']
                if lo + g['bytes_per_lane'] > self.r['capacity']:
                    raise _Blocked('address_capacity')
                slots[family, k] = lo
            lo, hi = self.interval((family, k), slots)
            if hi > self.r['capacity'] or any(lo < b and a < hi for a, b in self.r['reserved']):
                raise _Blocked('address_capacity_or_reserved_area')

        def blockers(access, location):
            reasons = []
            for n, old, old_location in self.leases:
                if access['space'] == old['space'] == 'LMEM':
                    same = self.overlap(location, old_location, slots)
                else:
                    same = (access['space'] == old['space'] and access['storage'] == old['storage'] and
                            region_relation(access['region'], old['region']) != 'proven_disjoint')
                if not same:
                    continue
                rights = self.rights[n]
                if access['mode'] & 2 and old['mode'] & 1 and rights['source'] is not True:
                    reasons.append(('source_still_in_use', n))
                if access['mode'] & 2 and old['mode'] & 2 and not (rights['complete'] is True and rights['target'] is True):
                    reasons.append(('output_version_pending_write', n))
                if access['mode'] & 1 and old['mode'] & 2 and 'device' not in rights['visible']:
                    reasons.append(('input_result_not_visible', n))
            return reasons

        for i, a in enumerate(t['accesses']):
            if a['space'] != 'LMEM':
                blocked = blockers(a, None)
                if blocked:
                    raise _Blocked(blocked[0][0], [n for _, n in blocked])
                bindings.append(a['storage'] + '/v0')
                current.append((a, None))
                continue
            family = self.object_family[a['storage']]
            read_slot = locations.get(self.reads.get((name, i))) if a['mode'] & 1 else None
            if a['mode'] & 1 and read_slot is None:
                raise _Blocked('producer_location_unavailable')
            chosen, refusals = None, []
            choices = [read_slot[1]] if a['mode'] & 1 else (range(self.r['versions']) if write_slot is None else [write_slot])
            for k in choices:
                candidate = (family, k)
                try:
                    address(family, k)
                except _Blocked as exc:
                    refusals.append(exc)
                    continue
                if a['mode'] & 2 and any(self.remaining.get(v, set()) - {name} and
                        self.overlap(candidate, loc, slots) for v, loc in self.locations.items()):
                    refusals.append(_Blocked('value_has_future_consumers'))
                    continue
                blocked = blockers(a, candidate)
                if blocked:
                    refusals.append(_Blocked(blocked[0][0], [n for _, n in blocked]))
                    continue
                chosen = candidate
                break
            if chosen is None:
                raise _Blocked('/'.join(sorted({r.reason for r in refusals})), set().union(*(r.tasks for r in refusals)))
            if a['mode'] & 2:
                locations[name, i] = chosen
            aid = a['storage'] + '/v' + str(chosen[1])
            native = deepcopy(self.p['objects'][a['storage']]['native'])
            native['address'] = slots[chosen]
            if 'banks_touched_per_lane_envelope' in native:
                lo, hi = self.interval(chosen, slots)
                width = native['bank_bytes']
                native['banks_touched_per_lane_envelope'] = list(range(lo // width, (hi-1) // width + 1))
            bindings.append(aid)
            allocs[aid] = {'object': a['storage'], 'version': chosen[1], 'space': 'LMEM', 'native': native}
            current.append((a, chosen))
        intervals = self.active_intervals(slots=slots)
        intervals += [self.interval(loc, slots) for _, loc in current if loc is not None]
        occupied = union_bytes(intervals)
        if occupied > self.r['budget']:
            raise _Blocked('live_allocation_budget', [n for n in self.order if not self.fully_reusable(n)])
        after = {v: cs - {name} for v, cs in self.remaining.items()}
        value_pressure = union_bytes([self.interval(loc, slots) for v, loc in locations.items() if after.get(v)])
        return bindings, allocs, slots, locations, after, current, occupied, value_pressure

    def fully_reusable(self, n):
        s = self.rights[n]
        return all(s[k] is True for k in ('complete', 'source', 'target', 'config')) and self.visibility_consumers <= set(s['visible'])

    def issue(self, name, fit, record=True):
        bindings, allocs, self.slots, self.locations, self.remaining, accesses, occupied, pressure = fit
        released = True if returned_configuration(self.tasks[name], self.p, self.c) else self.capture
        self.rights[name] = {'complete': False, 'source': False, 'target': False, 'config': released, 'visible': []}
        self.leases.extend((name, a, loc) for a, loc in accesses)
        self.order.append(name)
        if record:
            self.q['bindings'][name] = bindings
            self.q['allocations'].update(allocs)
            if self.tasks[name]['states']:
                self.q['events'].append({'kind': 'configure', 'task': name})
            self.q['events'].append({'kind': 'issue', 'task': name})
            self.decisions.append({'task': name, 'during_bytes_per_lane': occupied,
                                   'future_value_bytes_per_lane': pressure,
                                   'issued_without_completion': sum(s['complete'] is not True for s in self.rights.values())})

    def grant(self, covers):
        f = self.rule['facts']
        for n in covers:
            s = self.rights[n]
            # Rights are distinct, even though this first producer requires a
            # rule capable of granting all of them. No done=>release inference.
            for field, key in (('execution_complete', 'complete'), ('source_reusable', 'source'),
                               ('target_reusable', 'target'), ('configuration_reusable', 'config')):
                if known(f.get(field), self.c) is True:
                    s[key] = True
            s['visible'] = sorted(set(s['visible']) | set(known(f.get('target_visible_to'), self.c) or ()))

    def wait(self, requested, reasons):
        covers = list(self.order) if self.rule['coverage'] == 'all_prior_tasks' else [n for n in self.order if n in requested]
        if not covers or all(self.fully_reusable(n) for n in covers):
            raise _Stop('no_progress_wait:' + str(reasons))
        self.q['events'].append({'kind': 'wait', 'rule': self.rule_name, 'covers': covers,
                                'reasons': reasons, 'source': 'synthetic offline dependency/resource wait',
                                'requested_tasks': sorted(requested), 'coverage_model': self.rule['coverage']})
        self.grant(covers)

    def continuation(self, name, fit):
        # One-step dead-end check AFTER a hypothetical admissible drain, not an
        # assumption that actual issues finish. No verifier is called here.
        saved = (self.slots, self.locations, self.remaining, self.rights, self.leases, self.order)
        self.rights, self.leases, self.order = deepcopy(self.rights), list(self.leases), list(self.order)
        try:
            self.issue(name, fit, record=False)
            self.grant(self.order)
            if len(self.order) == len(self.names):
                return True
            for n in self.names:
                if n in self.rights or not self.pred[n] <= self.rights.keys():
                    continue
                try:
                    self.fit(n)
                    return True
                except _Blocked:
                    pass
            return False
        finally:
            self.slots, self.locations, self.remaining, self.rights, self.leases, self.order = saved

    def generate(self):
        while len(self.order) < len(self.names):
            choices, blocked = [], []
            for index, n in enumerate(self.names):
                if n in self.rights or not self.pred[n] <= self.rights.keys():
                    continue
                try:
                    fit = self.fit(n)
                    if not self.continuation(n, fit):
                        raise _Blocked('bounded_one_step_resource_dead_end')
                except _Blocked as exc:
                    blocked.append({'task': n, 'reason': exc.reason, 'blockers': sorted(exc.tasks)})
                    continue
                t = self.tasks[n]
                prepares = any(a['space'] == 'LMEM' and a['mode'] & 2 for a in t['accesses']) and not any(a['space'] == 'LMEM' and a['mode'] & 1 for a in t['accesses'])
                priority = (not prepares, -self.height[n], index) if self.policy == 'async_ready_first' else (fit[-1], fit[-2], index)
                choices.append((priority, n, fit))
            if choices:
                _, name, fit = min(choices, key=lambda x: x[0])
                self.issue(name, fit)
            else:
                requested = {n for b in blocked for n in b['blockers'] if not self.fully_reusable(n)}
                if not requested:
                    raise _Stop('bounded_greedy_blocked_not_infeasibility_proof:' + str(blocked))
                self.wait(requested, blocked)
        requested = {n for n in self.order if not self.fully_reusable(n)}
        if requested:
            self.wait(requested, [{'reason': 'final_drain_and_output_visibility'}])
        return self.q, {'steps': self.steps, 'decisions': self.decisions,
                        'slot_addresses': [{'family': f, 'slot': k, 'address': a} for (f, k), a in self.slots.items()],
                        'wait_coverage': self.rule['coverage'], 'resource_limits': self.r,
                        'value_lifetime': 'completion does not discard values with future consumers',
                        'backend_application': False}


def propose_async_plans(program, contract, context, *, max_candidates=3, max_steps=1024):
    fingerprints = [digest(x) for x in (program, contract, context)]
    out = {'schema': 1, 'kind': 'BOUNDED_ASYNC_PLAN_PREVIEW',
           'binding_version': 'rv-async-inputs-v1',
           'compiler_only': True, 'applied_to_IR': False, 'status': 'COMPLETE',
           'input_fingerprints': fingerprints, 'candidates': [], 'stopped': [],
           'limits': {'max_tasks': 32, 'max_candidates': max_candidates, 'max_steps_per_strategy': max_steps},
           'objective': 'bounded asynchronous structural preview; no hardware performance claim'}
    if type(max_candidates) is not int or not 1 <= max_candidates <= 3 or type(max_steps) is not int or not 1 <= max_steps <= 4096:
        out['status'] = 'INVALID_ANALYSIS_BUDGET'
        return out
    if len(program['tasks']) > 32 or any(len(t['accesses']) > 64 or len(t['states']) > 64 for t in program['tasks']):
        out.update(status='BOUNDED_OR_BLOCKED', stopped=[{'reason': 'task_analysis_budget_exhausted'}])
        return out
    baseline = original_plan(program)
    if context.get('domain') == 'synthetic_test':
        baseline['events'] = _events(program, list(baseline['task_sources']))
        issued = []
        for e in baseline['events']:
            if e['kind'] == 'issue': issued.append(e['task'])
            elif e['kind'] == 'wait':
                e['reasons'] = [{'reason': 'M3_per_operation_full_wait_control'}]
                if contract.get('waits', {}).get('all', {}).get('coverage') == 'all_prior_tasks':
                    e['covers'] = list(issued)
                    e['coverage_model'] = 'all_prior_tasks'
    def append(label, q, notes):
        verdict = verify_plan(program, q, contract, context).as_dict()
        index = len(out['candidates'])
        # A provenance receipt, not a semantic certificate. Consumers must
        # compare the source inputs AND independently verify the actual plan.
        out['candidates'].append({'index': index, 'strategy': label, 'plan': q,
                                 'binding': digest([fingerprints, index, label, q]),
                                 'notes': notes, 'verification': verdict,
                                 'retention': 'contract_valid' if verdict['status'] == 'VALID_UNDER_CONTRACT' else 'unproven' if verdict['status'] == 'UNKNOWN' else 'rejected'})
    append('per_operation_wait', baseline, {'meaning': 'M3 synthetic full-wait control; real path retains original observed wait requests'})
    resource, bad, gaps = bounds(program, context)
    cbad, cgaps = check_contract(contract, context)
    for policy in ('async_ready_first', 'async_memory_pressure'):
        try:
            if len(out['candidates']) >= max_candidates:
                raise _Stop('candidate_budget_exhausted')
            if bad or gaps or cbad or cgaps:
                raise _Stop('resource_or_contract_unavailable:' + ','.join(bad + gaps + cbad + cgaps))
            if program['obligations']:
                raise _Stop('unresolved_program_obligations')
            q, notes = _Builder(program, baseline, contract, resource, policy, max_steps, validation_goal(context)).generate()
            append(policy, q, notes)
        except _Stop as exc:
            out['stopped'].append({'strategy': policy, 'reason': str(exc), 'fallback': 'original_path_unapplied'})
    if out['stopped']: out['status'] = 'BOUNDED_OR_BLOCKED'
    assert fingerprints == [digest(x) for x in (program, contract, context)], 'producer mutated input'
    return out


def preview_safely(program, contract, context, *, limits=None):
    try:
        if limits is not None and (not isinstance(limits, dict) or any(k not in ('max_candidates', 'max_steps') for k in limits)):
            return {'status': 'INVALID_ANALYSIS_BUDGET', 'kind': 'BOUNDED_ASYNC_PLAN_PREVIEW',
                    'compiler_only': True, 'applied_to_IR': False, 'candidates': []}
        return propose_async_plans(program, contract, context, **(limits or {}))
    except Exception as exc:
        return {'status': 'proposal_failed', 'kind': 'BOUNDED_ASYNC_PLAN_PREVIEW',
                'compiler_only': True, 'applied_to_IR': False, 'candidates': [],
                'diagnostics': [type(exc).__name__ + ': ' + str(exc)], 'meaning': 'not a proof of no legal plan'}


def async_synthetic_projection(program, *, capacity, budget, outstanding, wait_coverage, capture_at_issue=False):
    """Explicit test assumptions, including opposite capture controls; no IR edit."""
    p, c, ctx = synthetic_projection(program, capacity=capacity, budget=budget)
    assumptions = p['projection']['assumptions']
    assumptions[:] = [x for x in assumptions if not x.startswith('synthetic outstanding-command')]
    assumptions.extend([f'issued-without-completion command limit={outstanding}; NOT engine count',
                        f'synthetic wait coverage={wait_coverage}; NOT an RV API claim',
                        f'configuration capture at issue={capture_at_issue}; original shared state identities retained'])
    c['waits']['all']['coverage'] = wait_coverage
    c['facts']['configuration_capture_at_issue'] = fact(capture_at_issue, 'SYNTHETIC', ['explicit projection assumption; compare false control'])
    ctx['resources']['program_digest'] = digest(p)
    ctx['resources']['outstanding_commands'] = fact(outstanding, 'SYNTHETIC', ['explicit projection command credit'])
    return p, c, ctx
