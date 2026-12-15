# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent, read-only consumers for the no-control comparison."""
from copy import deepcopy
import re

from .rv_contracts import digest
from .rv_mapping_types import wire_equal
from .rv_native_facts import need

VERSION = 'rv-order-v1'
ET_REL_VERSION = 'rv-serial-object-v1'
MODEL_UNIT_VERSION = 'rv-serial-model-unit-v1'
DESCRIPTOR_VERSION = 'rv-order-v2'
REF_GUARD = '#error TILELANG_RV_SERIAL_REFERENCE_DO_NOT_COMPILE\n'
CLOSED = dict(execution_allowed=False, SDK_wait_binding='UNBOUND', H=0,
              real_kernel='UNKNOWN', host='UNPROVEN', domain='synthetic_test')


GUARDS = ('prior_drain', 'numeric_state_disjoint', 'issue_preserves_prepared',
          'exclusive_descriptors', 'stable_views', 'normal_acceptance_and_progress',
          'complete_visible_released', 'credit_return')


SERIAL_GUARDS = ('prior_drain', 'exclusive_descriptors', 'stable_views',
                 'normal_acceptance_and_progress', 'complete_visible_released', 'credit_return')


def validate(cfg):
    from .rv_role_layout_check import validate as validate_roles
    from .rv_load_reference_check import VERSION as loads
    from .rv_mixed_prefix_check import VERSION as prefix
    need('snapshot_study' not in cfg and 'scope_text' not in cfg
         and cfg.get('prefix_study') == prefix and cfg.get('load_reference') == loads
         and cfg.get('scenario') == 'P0' and cfg.get('credits') == 2
         and wire_equal(cfg.get('class_limits'), {'tensor_dma':1,'tensor_arithmetic':1}),
         'ordered studies require separate P0 and no control request')
    validate_roles(cfg.get('role_study'))
    req = cfg['order_study']
    if type(req) is dict and req.get('version') == MODEL_UNIT_VERSION:
        from .rv_order_layout_check import VERSION as layout
        need(cfg.get('layout_study') == layout and cfg['role_study']['roles'] == 'inputs_and_output'
             and wire_equal(req, dict(version=MODEL_UNIT_VERSION, route='serial',
                                      domain='synthetic_test', target='cmodel', format='TEST_SOURCE')),
             'invalid serial model test request')
        return
    if type(req) is dict and req.get('version') == ET_REL_VERSION:
        from .rv_order_layout_check import VERSION as layout
        need(cfg.get('layout_study') == layout and cfg['role_study']['roles'] == 'inputs_and_output'
             and wire_equal(req, dict(version=ET_REL_VERSION, route='serial',
                                      domain='synthetic_test', target='cmodel', format='ET_REL')),
             'invalid static serial request')
        return
    if type(req) is dict and req.get('version') == DESCRIPTOR_VERSION:
        from .rv_descriptor_check import spare
        route = req.get('route')
        need(route in ('descriptor', 'compare') and spare(cfg.get('descriptor_pool')) is not None,
             'serial descriptor scope')
        guards = SERIAL_GUARDS if route == 'descriptor' else GUARDS
        need(wire_equal(req, dict(version=DESCRIPTOR_VERSION, domain='synthetic_test',
                                  route=route, assumptions=dict.fromkeys(guards, True))),
             'serial descriptor assumptions')
        return
    need(type(req) is dict and req.get('route') in ('reference','serial','first'),
         'ordered study route')
    expected = dict(version=VERSION, domain='synthetic_test', route=req['route'])
    if req['route']=='first':
        expected['assumptions'] = dict.fromkeys(GUARDS,True)
    need(wire_equal(req,expected), 'invalid ordered study')


def reference(ordinary, observed, program):
    """Walk both inputs, keeping all bytes including both guards and wrapper."""
    lines = iter(observed['source'].splitlines(True))
    need(next(lines)==REF_GUARD, 'reference guard')
    sync = 'rvt_sync_i(0xdeadbeef, 0);\n'
    ops, spans, repeats, wrapper = [], [], 1, 0
    for line in ordinary.splitlines(True):
        need(next(lines)==line, 'ordinary source mismatch')
        loop = re.fullmatch(r'  for \(int32_t (\w+) = 0; \1 < (\d+); \+\+\1\) \{\n',line)
        if loop:
            repeats = int(loop[2])
        issue = re.fullmatch(r'( +)rvt_(dma_ld|dma_st|fadd)\((.+)\);\n',line)
        if issue:
            need(next(lines)==issue[1]+sync, 'serial wait position')
            ops.append('tl.tpu.add' if issue[2]=='fadd' else 'tl.tpu.copy')
            spans.append(line+issue[1]+sync)
        if line=='  '+sync:
            wrapper += 1
    need(next(lines,None) is None and wrapper==1 and 1<=repeats<=8
         and ops*repeats==[t['operation'] for t in program['tasks']], 'reference body')
    emitted = [e for e in observed['events'] if e['kind']=='operation']
    need([e['operation'] for e in emitted]==ops and all(
        e['emitted_c'].endswith(tail) for e,tail in zip(emitted,spans)), 'reference observation')
    return len(ops)*repeats


def audit(real, spec, cfg, images, ordinary, identity, anchor, observed, *, role_inputs=None):
    try:
        validate(cfg)
        from .rv_mixed_check import check_projection
        check_projection(real['lifecycle'],spec['program'],spec['contract'],spec['context'])
        stages = real['allocation_use_index']['stages']
        names = ('input','before_address','after_address')
        need(len(images)==len(names) and all(
            digest(image)==stages[name]['ir_digest'] for name,image in zip(names,images)),
            'wrong source IR')
        need('snapshot' not in anchor and 'native' not in anchor, 'borrowed control')
        if 'trial' in anchor:
            need(anchor['control']=='NOT_REQUESTED', 'control state')
        if ('subset_study' in cfg or cfg['order_study']['version'] in
                (DESCRIPTOR_VERSION, ET_REL_VERSION, MODEL_UNIT_VERSION)):
            # Root inputs belong to the caller. A re-signed descriptor receipt
            # cannot supply its own budget or original assignment.
            from .rv_role_layout_check import audit as check_role
            from .rv_execution_check import check as check_stage
            need(type(role_inputs) is tuple and len(role_inputs) == 4, 'missing role inputs')
            need(check_role(real, spec, cfg, *role_inputs, anchor) == 'MATCHED',
                 'serial descriptor allocation')
            trial = anchor['trial']
            need(check_stage(real, spec, trial, cfg, trial['conditional']) == 'MATCHED',
                 'serial descriptor source stages')
        ref = observed['reference']
        reference(ordinary,ref,spec['program'])
        baseline = deepcopy(real['emission_events'])
        for event in baseline:
            if event['kind']=='operation':
                line = event['emitted_c'].splitlines()[-1]
                event['emitted_c'] += line[:len(line)-len(line.lstrip())]+'rvt_sync_i(0xdeadbeef, 0);\n'
        need(set(ref)=={'source','events'} and wire_equal(ref['events'],baseline),
             'reference event drift')
        want = dict(CLOSED, version=cfg['order_study']['version'], control='NOT_REQUESTED', reference=ref,
                    root=digest([cfg,anchor,ordinary,identity,images[2]]))
        if cfg['order_study']['route']!='reference':
            need('trial' in anchor, 'role assignment required')
            from .rv_order_text_check import verify
            trial = anchor['trial']
            need(wire_equal(trial['shadow']['source_identity'],identity), 'compiler identity')
            labels = ['S_order']
            if want['version'] == DESCRIPTOR_VERSION:
                labels.append('S_desc')
            if cfg['order_study']['route'] in ('first', 'compare'):
                labels.append('G_pre')
            for label in labels:
                v = observed[label]
                verify(real,spec,cfg,anchor,label,want['root'],v)
                want[label] = v
            if 'S_desc' in labels:
                from .rv_order_delta import contrast
                want['contrast'] = contrast(anchor, want)
        return 'MATCHED' if wire_equal(observed,want) else 'INVALID'
    except (ValueError, StopIteration, IndexError, TypeError, KeyError, AttributeError, RecursionError):
        return 'INVALID'
