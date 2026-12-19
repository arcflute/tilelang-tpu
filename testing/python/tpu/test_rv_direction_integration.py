# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Opt-in compiler-only integration. No SDK, linker or executable target."""
from contextlib import ExitStack
from copy import deepcopy
from unittest.mock import patch

from test_rv_desc_integration import (WORK, options, observe, make, compile_one, save,
                                      rv_snapshot_scope, rv_scope_text)
from tilelang.engine import (rv_first_pair_check as base, rv_pair_direction as producer,
                             rv_pair_direction_check as check)


def run():
    cfg = dict(options(32832), first_pair_study=base.VERSION, direction_study=dict(
        version=check.VERSION, domain='synthetic_test', target='cmodel', purpose='ET_REL_ONLY',
        add_issue_preserves_dma=True, no_async_config_writers=True,
        scope_preserves_configuration=True, both_directions_progress=True))
    program = make(2)
    unsupported = {}
    original = compile_one('off', program).kernel_source
    assert compile_one('explain', program, rv_taskgraph='explain').kernel_source == original
    for key, value in [('target', 'invalid'), ('both_directions_progress', 1)]:
        rejected = deepcopy(cfg)
        rejected['direction_study'][key] = value
        item = compile_one('reject_' + key, program, rv_taskgraph='explain', rv_mixed_preview=rejected)
        unsupported[key] = item.rv_analysis['mixed_preview']['direction_units']
        assert item.kernel_source == original and unsupported[key]['status'] == 'UNSUPPORTED'
    save(WORK/'unsupported.json', unsupported)
    emit = producer._emit
    from tilelang.engine.rv_contracts import digest
    describe = producer.describe_matrix

    def resigned(*args):
        result = describe(*args)
        if result['status'] == 'OBSERVED':
            item = result['units']['G_pre_rev']
            issued = [e for e in item['check']['ledger']['events'] if e[0] == 'issue']
            issued[2][1], issued[3][1] = issued[3][1], issued[2][1]
            result['binding'] = digest([result['root'], result['units'], result['comparison']])
        return result

    with patch.object(producer, 'describe_matrix', resigned):
        product = compile_one('forged', program, rv_taskgraph='explain', rv_mixed_preview=cfg)
        item = product.rv_analysis['mixed_preview']['direction_units']
        save(WORK/'forged.json', dict(status=item['status'], exported='units' in item,
                                       unchanged=product.kernel_source == original))
        assert item['status'] == 'INVALID' and 'units' not in item and product.kernel_source == original
    direct = []

    def broken(*args):
        native = emit(*args)
        native['events'].pop()
        return native

    with patch.object(producer, '_emit', broken):
        bad, _ = observe('bad', program, cfg, original)
        failed = bad['direction_units']
        assert failed['status'] == 'INVALID' and 'units' not in failed

    def challenge(*args):
        if not direct:
            for key in ('tr', 'source', 'prefix', 'issue_rank', 'wait', 'step', 'span'):
                rows = deepcopy(args[-1])
                load, = (r for r in rows if r['step'] == 'prepare')
                add, = (r for r in rows if r['step'] == 'join')
                if key == 'prefix':
                    prior = add[key].split(',')
                    add[key] = ','.join(prior[:-2] + prior[-2:][::-1])
                elif key == 'wait':
                    add[key] = str(int(add[key]) + 2)
                elif key == 'issue_rank':
                    load[key] = load['rank']
                else:
                    load[key] = rows[0][key]
                try:
                    emit(*args[:-1], rows)
                except Exception as exc:
                    direct.append([key, type(exc).__name__])
                else:
                    raise AssertionError(key)
        return emit(*args)

    with patch.object(producer, '_emit', challenge):
        good, _ = observe('pair', program, cfg, original)
    result = good['direction_units']
    assert result['status'] == 'OBSERVED', result.get('reason')
    assert not result['SAFE_TO_RUN'] and not result['execution_allowed'] and len(direct) == 7
    for receipt in (good['first_pair_units'], result):
        for k, entry in receipt['units'].items():
            (WORK/'pair'/(k+'.test.c')).write_bytes(entry['native']['source'].encode())
    assert set(result['units']) == set(check.DIRECTIONS)
    for case, q in [('bad', bad), ('pair', good)]:
        folder = WORK/case
        shadow = q['role_comparison']['trial']['shadow']
        for k in ('S_order', 'S_desc', 'G_pre'):
            (folder/(k+'.c')).write_bytes(q['ordered'][k]['native']['source'].encode())
        (folder/'role.c').write_bytes(shadow['schedule_source'].encode())
        for end in ('before', 'after'):
            (folder/('role_'+end+'.tir')).write_text(shadow['schedule_'+end+'_text'])
    assert compile_one('off', program).kernel_source == original
    third = make(3)
    cross = deepcopy(cfg)
    cross['address_study']['max_end'] = cross['execution_study']['max_end'] = 24640
    standard = compile_one('off3', third).kernel_source
    holdout = compile_one('n3', third, rv_taskgraph='explain', rv_mixed_preview=cross)
    preview = holdout.rv_analysis['mixed_preview']
    assert standard == holdout.kernel_source and preview['direction_units']['status'] == 'UNSUPPORTED'
    save(WORK/'n3.json', dict(ordinary=digest(standard), result=preview['direction_units'],
                              control=preview.get('first_pair_units'), preview=preview['status']))
    save(WORK/'reentry.json', dict(rejected=failed, direct=direct, recovered=result['binding'],
                                  ordinary_unchanged=True))


if __name__ == '__main__':
    with ExitStack() as stack:
        traps = [stack.enter_context(patch.object(obj, name, side_effect=AssertionError(name)))
                 for obj, name in ((rv_snapshot_scope, 'plan'), (rv_scope_text, 'describe'))]
        run()
        assert not any(t.call_count for t in traps)
