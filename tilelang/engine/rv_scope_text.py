# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""The only live handles here are CPU compiler nodes, scoped to one preview."""
from .rv_contracts import digest
from .rv_native_facts import need
from .rv_scope_text_check import VERSION, binding


def describe(assigned, target, program, receipt, export, prefix, request, overlay):
    import tvm
    from .rv_shadow_schedule import source_calls

    shadow = receipt['shadow']
    need(overlay['status']=='CONDITIONAL' and prefix['structural_match'] is True
         and shadow['schedule_after_address']==tvm.ir.save_json(assigned),
         'scoped text needs the exact selected assignment')
    key = binding(receipt, export, prefix, request, overlay)
    route = ''.join(''.join(str(a[2])+',' for a in op['slots'])+';' for op in prefix['commands'])
    events = shadow['native_descriptor']
    header = dict(version=VERSION, entity=key, pool=events[0]['pool'], route=route,
                  count=str(len(overlay['controls'])), limit=str(request['actions']))
    actions = [dict(kind=x['kind'], group=str(x['group']), id=x['id'].split('/')[1],
                    left=str(x['left']), right=str(x['right']), entity=key)
               for x in overlay['controls']]
    calls = source_calls(assigned,shadow['allocated_facts'],program)
    native = tvm._ffi.get_global_func('target.describe.tilelang_rv_mixed_shadow_v3')
    result = native(assigned,target,*(tvm.runtime.convert(x) for x in (events,calls,header,actions)))
    text = str(result['source'])
    log = [{str(k):str(v) for k,v in item.items()} for item in result['events']]
    return dict(header=header, actions=actions, source=text, events=log,
                binding=digest([key,text,log]), domain='synthetic_test',
                SDK_wait_binding='UNBOUND', execution_allowed=False)
