# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Compiler-only N2 comparison. No subprocess, model loader or launch."""
from contextlib import ExitStack
from copy import deepcopy
from unittest.mock import patch
from test_rv_desc_integration import (WORK, options, observe, make, compile_one, save,
                                      rv_snapshot_scope, rv_scope_text)
from tilelang.engine import rv_first_pair as producer, rv_first_pair_check as check


def run():
    cfg = dict(options(32832), first_pair_study=check.VERSION)
    program = make(2)
    original = compile_one('off', program).kernel_source
    assert compile_one('explain', program, rv_taskgraph='explain').kernel_source == original
    emit = producer._emit
    direct = []

    def missing(*args):
        result = emit(*args)
        raw = result['source']
        result['source'] = raw[:raw.index('  rvt_sync_i(')] + raw[raw.index(';\n', raw.index('  rvt_sync_i('))+2:]
        return result

    with patch.object(producer, '_emit', missing):
        bad, _ = observe('bad', program, cfg, original)
        failed = bad['first_pair_units']
        assert failed['status'] == 'INVALID' and 'units' not in failed

    def challenge(*args):
        if not direct:
            for key in ('tr', 'prefix', 'step'):
                altered = deepcopy(args[-1])
                edited = next(r for r in altered if r['step'] == 'rename')
                edited[key] = {'tr': '9', 'prefix': '', 'step': 'prepare'}[key]
                try:
                    emit(*args[:-1], altered)
                except Exception as exc:
                    direct.append([key, type(exc).__name__])
                else:
                    raise AssertionError(key)
        return emit(*args)

    with patch.object(producer, '_emit', challenge):
        m, _ = observe('pair', program, cfg, original)
    result = m['first_pair_units']
    assert result['status'] == 'OBSERVED', result.get('reason')
    assert not result['SAFE_TO_RUN'] and not result['execution_allowed'] and len(direct) == 3
    for k, entry in result['units'].items():
        (WORK/'pair'/(k+'.test.c')).write_bytes(entry['native']['source'].encode())
    for case, q in [('bad', bad), ('pair', m)]:
        folder = WORK/case
        shadow = q['role_comparison']['trial']['shadow']
        for k in ('S_order', 'S_desc', 'G_pre'):
            (folder/(k+'.c')).write_bytes(q['ordered'][k]['native']['source'].encode())
        (folder/'role.c').write_bytes(shadow['schedule_source'].encode())
        for end in ('before', 'after'):
            (folder/('role_'+end+'.tir')).write_text(shadow['schedule_'+end+'_text'])
    assert compile_one('off', program).kernel_source == original
    save(WORK/'reentry.json', dict(rejected=failed, direct=direct, recovered=result['binding'],
                                  ordinary_unchanged=True))


if __name__ == '__main__':
    with ExitStack() as stack:
        traps = [stack.enter_context(patch.object(obj, name, side_effect=AssertionError(name)))
                 for obj, name in ((rv_snapshot_scope, 'plan'), (rv_scope_text, 'describe'))]
        run()
        assert not any(t.call_count for t in traps)
