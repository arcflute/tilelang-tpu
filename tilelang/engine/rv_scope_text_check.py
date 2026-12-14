# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent, exact-delta reader for a protected RV scope observation."""
import re

from .rv_contracts import digest
from .rv_mapping_types import wire_equal
from .rv_native_facts import need
from .rv_shadow_schedule_check import MIXED_GUARD

VERSION = 'synthetic-scopes-v3'
_ACTION = re.compile(r'  __tilelang_shadow_scope_(open|close)\(([0-9]{1,2})\);\n')
_WAIT = re.compile(r'  __tilelang_shadow_wait\(([0-9]{1,3})\);\n')


def binding(entity, export, prefix, request, overlay):
    return digest([VERSION, entity, export, prefix, request, overlay])


def recover(original, text, cuts, artifact):
    """Recognize insertions at exact V2 line boundaries. Neither guard is removed."""
    need(type(text) is str and original.startswith(MIXED_GUARD) and text.startswith(MIXED_GUARD)
         and len(text)<=len(original)+2048, 'protected scopes only')
    original = original.splitlines(keepends=True)
    lines = text.splitlines(keepends=True)
    k = wait = 0
    active = False
    actions = []
    for i,line in enumerate(lines):
        match = _ACTION.fullmatch(line)
        if not match:
            need(k<len(original) and line==original[k], 'unexpected V3 bytes')
            k += 1
            mark = _WAIT.fullmatch(line)
            if mark:
                need(not active and str(cuts[wait]['marker'])==mark[1], 'crossed or altered wait')
                wait += 1
            continue
        kind,number = match.groups()
        need(0<wait<len(cuts) and str(len(actions))==number and len(actions)<32
             and len(cuts[wait]['pending'])==2, 'scope position')
        if kind=='open':
            need(not active and _WAIT.fullmatch(lines[i-1]), 'must open after previous wait')
            right = cuts[wait-1]['marker']+1
        else:
            need(active and i+1<len(lines) and _WAIT.fullmatch(lines[i+1]), 'must close before wait')
            right = cuts[wait]['marker']
        actions.append(dict(id='control/'+number, kind=kind, group=wait,
                            left=right-1, right=right, artifact=artifact))
        active = not active
    need(not active and k==len(original) and wait==len(cuts), 'incomplete text')
    return actions


def check(real,spec,receipt,cfg,export,prefix,choice,overlay,result):
    """Audit an already checked choice. No selector, control planner or emitter."""
    from . import rv_mixed_prefix_check, rv_snapshot_check
    try:
        need(cfg['scope_text']==VERSION and cfg['prefix_study']==rv_mixed_prefix_check.VERSION
             and wire_equal(choice['request'], cfg['execution_study'])
             and overlay['status']=='CONDITIONAL' and export['decision']==digest(choice)
             and wire_equal(choice['selected'],export['selected']), 'not eligible for V3')
        status = rv_mixed_prefix_check.check(real,spec,receipt,cfg,export,prefix)
        need(status=='MATCHED', 'unverified wait prefix')
        model = cfg['snapshot_study']
        shadow = receipt['shadow']
        text = result['source']
        actions = recover(shadow['schedule_source'],text,prefix['cuts'],overlay['artifact'])
        need(wire_equal(actions,overlay['controls']), 'scope not in selected overlay')
        # Reproduce register ownership, the counter stream, late residue, gates,
        # exact enabled input reads and independent stage counts at these cuts.
        check = rv_snapshot_check.check(receipt,choice,model,dict(overlay,controls=actions))
        if check=='BOUNDED':
            return check
        need(check=='MATCHED','invalid read or gate')
        key = binding(receipt,export,prefix,model,overlay)
        route = ''
        for op in shadow['allocated_facts']['operations']:
            for arg in op['accesses']:
                if arg['space']=='LMEM':
                    route += str(shadow['actual_addresses'][arg['owner']])+','
            route += ';'
        header = dict(version=VERSION,entity=key,route=route,pool=shadow['native_descriptor'][0]['pool'],
                      count=str(len(actions)),limit=str(model['actions']))
        table = [dict(id=str(j),kind=a['kind'],left=str(a['left']),right=str(a['right']),
                      group=str(a['group']),entity=key) for j,a in enumerate(actions)]
        # Native observations are coupled to the operation that reached a
        # marker. A close, that wait and the next open are three distinct rows.
        log = []
        for event in shadow['schedule_analysis']['emission_events']:
            if event['kind']!='shadow_wait':
                log.append(event)
                continue
            index = event['event_id']
            for kind in ('close','open'):
                if kind=='open':
                    log.append(event)
                for a in table:
                    if a['kind']==kind and a['right' if kind=='close' else 'left']==index:
                        log.append(dict(kind='shadow_scope',action=kind,group=a['group'],
                            function=event['function'],task_id=event['task_id'],id=a['id'],
                            right=a['right'],entity=key))
        expected = dict(header=header,actions=table,source=text,events=log,
            binding=digest([key,text,log]),domain='synthetic_test',
            SDK_wait_binding='UNBOUND',execution_allowed=False)
        need(wire_equal(result,expected), 'native record disagreement')
        return 'MATCHED'
    except (AttributeError,TypeError,LookupError,ValueError,RecursionError):
        return 'INVALID'
