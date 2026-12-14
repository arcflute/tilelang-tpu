# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Explicit differences between verified descriptions sharing one assigned module."""
import re

from .rv_contracts import digest
from .rv_mapping_types import wire_equal
from .rv_native_facts import need
from .rv_shadow_schedule_check import MIXED_GUARD


def _project(text, order, *, role=False):
    """Keep all non-marker lines, including guard and wrapper, for byte comparison."""
    need(text.startswith(MIXED_GUARD), 'unprotected order')
    tag = '' if role else ', 0xdeadbeef, 0'
    lines, waits, issues = [], [], []
    for line in text.splitlines(True):
        if '__tilelang_shadow_wait' in line:
            match = re.fullmatch(r'  __tilelang_shadow_wait\((\d+)'+tag+r'\);\n', line)
            event = 2 * len(issues) + len(waits)
            need(match and match[1] == str(event) and issues and issues[-1] == len(lines)-1
                 and (not waits or len(waits[-1][1]) < len(issues)), 'marker placement')
            waits.append([event, order[:len(issues)]])
        else:
            if re.match(r'  rvt_(?:dma_ld|dma_st|fadd)\(', line):
                issues.append(len(lines))
            lines.append(line)
    need(len(issues) == len(order) and waits and waits[-1][1] == order, 'missing drain')
    return lines, waits, issues


def contrast(anchor, verified):
    """Compare originals after structural audit. V2 is never re-emitted."""
    trial = anchor['trial']
    case = trial['staged']['case']
    pairs = [g for g in case['groups'] if len(g) == 2]
    order = [i for group in case['groups'] for i in group]
    need(pairs, 'no independent pair')
    load, add = pairs[0]
    rank = order.index(load)
    serial, desc = (verified[k] for k in ('S_order', 'S_desc'))
    a, b = (v['native']['source'] for v in (serial, desc))
    aa, bb = a.splitlines(True), b.splitlines(True)
    changed = [k for k, (x,y) in enumerate(zip(aa,bb)) if x != y]
    need(len(aa) == len(bb) and len(changed) == 2 and changed[1] == changed[0]+1,
         'non-local descriptor change')
    reg = case['issued'][load]['descriptors'][1]['descriptor_args'][0]
    for k, call in zip(changed, ('rvt_tr', 'rvt_dma_ld')):
        old, new = (re.fullmatch('  '+call+r'\((\d+), (.*)\);\n', t[k]) for t in (aa,bb))
        need(old and new and old[1] == '9' and new[1] == reg and old[2] == new[2],
             'changed operands')
    lines, waits, issues = _project(b, order)
    need(changed[1] == issues[rank]+rank and len(waits) == len(order)
         and wire_equal(serial['ledger']['flow'], desc['ledger']['flow'])
         and wire_equal(serial['ledger']['events'], desc['ledger']['events']),
         'changed serial flow or waits')
    result = dict(source=load, consumer_in_group=add, rank=rank, register=reg,
                  changed_lines=[k+1 for k in changed], serial_waits=waits,
                  scope='synthetic_test', SDK_equivalence='UNKNOWN', execution_allowed=False,
                  role=digest(trial['shadow']['schedule_source']),
                  between_issue_writes=None, late='MULTIPLE_PAIRS', pre='NOT_COMPARED')
    if len(pairs) != 1:
        return result
    late, cuts, indices = _project(trial['shadow']['schedule_source'], order, role=True)
    need(late == lines and indices == issues and
         [p for _,p in cuts] == [p for _,p in waits if len(p) != rank+1] and
         cuts == [[c['marker'], c['prefix']] for c in anchor['prefix']['cuts']],
         'late projection differs beyond one wait')
    i, j = indices[rank:rank+2]
    config = late[i+1:j]
    need(len(config) == 5 and all(x.startswith('  rvt_'+kind+'(') for x,kind in zip(
        config, ('tr','tr','tr','cfg_satu','cfg_round_mode'))), 'intervening actions')
    result.update(late='ONE_WAIT_BOUNDARY', late_waits=cuts, between_issue_writes=len(config),
                  marker_arity=dict(serial=3, role=1), removed_prefix=waits[rank][1])
    if 'G_pre' in verified:
        pre, other, pos = _project(verified['G_pre']['native']['source'], order)
        need(other == cuts and pos[rank:rank+2] == [j-1,j] and pre[:i] == late[:i]
             and pre[i:j-1] == config and pre[j-1] == late[i] and pre[j:] == late[j:],
             'configuration motion changed a view, operand or boundary')
        result.update(pre='CONFIGURATION_BEFORE_ISSUES', pre_between_issue_writes=0)
    return result
