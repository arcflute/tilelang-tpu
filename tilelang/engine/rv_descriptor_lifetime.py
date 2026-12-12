# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Read-only descriptor generations and outstanding obligations on the source ABI."""
from collections import Counter
from copy import deepcopy

from .rv_contracts import digest
from .rv_mapping_types import wire_equal


def fixed_obligations(analysis, rebound):
    """Request the observed order in the real domain, retaining fixed registers."""
    from .rv_lifecycle import original_plan
    from .rv_plan_verify import verify_plan
    source = analysis['lifecycle']
    probe = original_plan(source)
    for key in ('bindings', 'allocations', 'events'):
        probe[key] = deepcopy(rebound[key])
    group, groups = 0, {}
    for event in probe['events']:
        if event['kind'] == 'issue':
            groups[event['task']] = group
        if event['kind'] == 'wait':
            event['source'] = 'unbound abstract wait request'
            event.pop('coverage_model', None)
            group += 1
    actual = verify_plan(source, probe, analysis['capability_contract'],
                         analysis['verification_context']).as_dict()
    entries, counts = [], Counter()
    for index, record in enumerate(actual['obligations']):
        category = record['rule']
        if category == 'configuration_overwritten_in_flight':
            a, b = record['tasks']
            category = 'within_group' if groups[a] == groups[b] else 'across_unbound_wait'
        counts[category] += 1
        entries.append(dict(index=index, identity=digest(record), category=category,
                            tasks=record['tasks'], state=record['storage_or_state']))
    return dict(plan=probe, status=actual['status'], violations=actual['violations'],
                obligations=actual['obligations'], index=entries, counts=dict(counts),
                basis='fixed_source_ABI', source=digest(source))


def lifetimes(source, plan, case, identity):
    """Recover physical writes from parsed C. Link by task, never by C line."""
    tasks = source['tasks']
    sequence = [i for group in case['groups'] for i in group]
    if sorted(sequence) != list(range(len(tasks))):
        raise ValueError('descriptor coverage')
    issues = [(k, e['task']) for k, e in enumerate(plan['events']) if e['kind'] == 'issue']
    waits = [k for k, e in enumerate(plan['events']) if e['kind'] == 'wait']
    if [n for k, n in issues] != [tasks[i]['name'] for i in sequence] or len(waits) != len(case['groups']):
        raise ValueError('descriptor order')
    generation, current, uses = Counter(), {}, {}
    identity_key = digest([source, plan, case, identity])
    for i, op in enumerate(case['source']):
        for j, loc in enumerate(op['reads']):
            if loc in current:
                uses[current[loc]].append([i, j])
        current[op['dest']] = i
        uses[i] = []
    definitions, boundaries, last = [], [], {}
    order = 0
    for g, group in enumerate(case['groups']):
        changed, producers, consumers, slots = [], [], [], []
        for i in group:
            t, op = tasks[i], case['issued'][i]
            issue, name = issues[order]
            order += 1
            if op['name'] != name or issue == 0 or plan['events'][issue-1] != dict(kind='configure', task=name):
                raise ValueError('configuration adjacency')
            producers.append([name, t['resource'], issue])
            consumers.extend(uses[i])
            slots.append(dict(read=op['reads'], write=op['dest']))
            by_reg = {d['register']:d for d in op['descriptors']}
            for reg, payload in op['fields'].items():
                operand = by_reg.get(reg)
                idx = operand['index'] if operand else None
                logical = 'TR9' if op['kind']=='load' and idx == 1 else reg
                generation[reg] += 1
                record = dict(task=name, origin=t['origin'], iteration=t['iteration'], ordinal=i,
                              group=g, direction=op['kind'], operand=idx, logical=logical,
                              role=(('dst','lhs','rhs') if op['kind']=='add' else
                                    ('src','dst'))[idx] if operand else 'mode',
                              physical=reg, generation=generation[reg], payload=payload,
                              descriptor=operand, binding=op['bindings'][idx] if operand else None,
                              configure=issue-1, issue=issue, returned_before=issue+1,
                              version=(plan['allocations'][op['bindings'][idx]]['version']
                                       if operand else None),
                              data_consumers=uses[i], wait=waits[g], next_write=None,
                              identity=identity_key, hold=('until_group_wait' if case['profile']=='P0'
                                  or op['kind']=='add' and case['profile']=='P1' else 'issue_return'),
                              real_last_read='UNKNOWN', real_release='UNKNOWN')
                if reg in last:
                    prior = last[reg]
                    prior['next_write'] = dict(task=name, event=issue-1,
                        relation='same_group' if prior['group']==g else 'across_unbound_wait')
                definitions.append(record)
                last[reg] = record
                changed.append([reg, generation[reg]])
        prefix = [n for _, n in issues[:order]]
        if not wire_equal(plan['events'][waits[g]]['covers'], prefix):
            raise ValueError('incomplete prefix')
        boundaries.append(dict(event=waits[g], prefix=prefix, producers=producers, slots=slots,
                               configuration=changed, visible_to=consumers,
                               commands=dict(Counter(x[1] for x in producers)),
                               required=['complete', 'source_free', 'target_free', 'device_visibility',
                                         'configuration_free', 'return_credit'], SDK='UNBOUND'))
    checks = []
    for item in definitions:
        if item['logical']=='TR9' and item['direction']=='load':
            checks.append(dict(task=item['task'], generation=item['generation'],
                               binding=digest(item), diagnostic=audit_load(item,item,{})))
    return deepcopy(dict(source=digest(source), plan=digest(plan), build=digest(identity),
                         checks=checks, identity=identity_key,
                         observed=digest(case), definitions=definitions, waits=boundaries,
                         ownership='UNKNOWN', execution_allowed=False))


def audit_load(record, expected, observations):
    """Negative diagnostics only. Caller assertions cannot establish model facts."""
    try:
        if not wire_equal(record, expected) or expected['direction'] != 'load' or (
                expected['logical'], expected['role']) != ('TR9', 'dst'):
            return dict(status='INVALID', reason='wrong_definition_or_source')
        for k in ('old_generation_read', 'early_overwrite', 'claimed_data_release'):
            if observations.get(k) is True:
                return dict(status='INVALID', reason=k)
        missing = [k for k in ('address', 'offset', 'stride_values', 'shape', 'layout',
                               'precision', 'subtype', 'dependency_metadata')
                   if k not in observations.get('read_fields', ())]
        gaps = [k for k in ('escaping_reference', 'unknown_callback', 'abnormal_exit',
                            'unmatched_build', 'implicit_alias') if observations.get(k) is not False]
        return dict(status='UNKNOWN', missing=missing, gaps=gaps,
                    reason='unverified_transitive_last_read', rights=[])
    except (TypeError, AttributeError, KeyError):
        return dict(status='INVALID', reason='malformed')
