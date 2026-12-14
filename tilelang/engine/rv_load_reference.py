# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Opt-in comparison of two load definitions and their first ordered consumer."""
from copy import deepcopy

from .rv_contracts import digest
from .rv_load_reference_check import VERSION, identity, physical_row


def describe(program, serial, selected, ordinary, export, prefix, native):
    stage = serial['staged']
    # Follow the symbolic expression back to both actual definitions. No
    # assignment is inferred from the parameter name or the slot number.
    node = next(i for i, op in enumerate(stage['case']['source']) if op['kind'] == 'add')
    sources = [arg[0] for arg in stage['source_values'][node]['arguments']]
    if len(sources) != 2 or len(set(sources)) != 2 or any(
            type(i) is not int or stage['case']['source'][i]['kind'] != 'load' for i in sources):
        raise ValueError('no unambiguous load pair')
    rows = []
    for i in sources + [node]:
        task = program['tasks'][i]
        uses = [[j, p] for v, j, p in stage['consumers'] if v == i]
        rows.append(dict(source=i, task=task['name'], iteration=task['iteration'],
                         origin=task['origin'], operation=task['operation'],
                         operands=task['source']['operand_origins'], span=task['source']['span'],
                         value=stage['source_values'][i]['value'], consumers=uses,
                         ordinary=[a['native'] for a in task['accesses']],
                         serial=physical_row(serial, i), selected=physical_row(selected, i)))
    order = [x['source'] for x in prefix['commands']]
    return deepcopy(dict(version=VERSION, domain='synthetic_test', execution_allowed=False,
                         binding=identity(program, serial, selected, ordinary, export, prefix, native),
                         roles=rows, matching_addresses=[
                             v['serial']['address']==v['selected']['address'] for v in rows],
                         after_second=order[2], serial_next=stage['case']['groups'][2][0],
                         waits=[x['marker'] for x in prefix['cuts'][:2]],
                         ordinary=digest(ordinary), ordinary_body_waits=0,
                         shadow_waits='position_only', real='UNKNOWN', history='not_supplied',
                         SDK_wait_binding='UNBOUND', queue_instances='UNKNOWN'))
