# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Compiler only. Use the offline bootstrap, without the SDK."""
from copy import deepcopy
from unittest.mock import patch

from test_rv_desc_integration import WORK, options, observe, make, compile_one, save
from tilelang.engine import rv_late_model as producer, rv_late_model_check as reader
from tilelang.engine.rv_contracts import digest


def request():
    return dict(options(32832, compare=False), late_model_study=dict(
        version=reader.VERSION, domain='synthetic_test', purpose='MODEL_TEST_SOURCE',
        target='cmodel', late_writes_preserve_dma=True, no_async_config_writers=True,
        numeric_state_disjoint=True))


def run():
    cfg = request()
    fn = make(2)
    ordinary = compile_one('off', fn).kernel_source
    assert compile_one('explain', fn, rv_taskgraph='explain').kernel_source == ordinary

    unsupported = {}
    for key, value in [('target', 'board'), ('direction', 'reverse'), ('late_writes_preserve_dma', 1)]:
        bad = deepcopy(cfg)
        bad['late_model_study'][key] = value
        product = compile_one(key, fn, rv_taskgraph='explain', rv_mixed_preview=bad)
        item = product.rv_analysis['mixed_preview']['late_model_unit']
        assert item['status'] == 'UNSUPPORTED' and product.kernel_source == ordinary
        unsupported[key] = item

    describe, emit, original_audit = producer.describe, producer._emit, producer.audit
    rejected = {}

    def forge(*args):
        unit = describe(*args)
        unit['instructions'][0]['span'] = unit['instructions'][-1]['span']
        return unit

    with patch.object(producer, 'describe', forge):
        product = compile_one('bad', fn, rv_taskgraph='explain', rv_mixed_preview=cfg)
        preview = product.rv_analysis['mixed_preview']
        refusal = preview['late_model_unit']
        assert refusal['status'] == 'INVALID' and 'unit' not in refusal and 'ordered' in preview
        assert product.kernel_source == ordinary

    def challenge(*args):
        import tvm
        for field in ('capacity', 'image', 'variant', 'version', 'prefix', 'tr', 'step', 'source', 'route', 'wait'):
            mod, target, image, events, calls, header, rows = args
            header, rows = dict(header), deepcopy(rows)
            load, = (x for x in rows if x['step'] == 'late')
            add, = (x for x in rows if x['step'] == 'join')
            if field == 'capacity':
                # Re-serialize the changed module too. The regions still point
                # to the original calls and the image equality check passes.
                gv, = mod.get_global_vars()
                func = mod[gv].with_attr('tilelang.tpu.lmem.problem.capacity',
                                         tvm.tir.IntImm('int64', 64))
                mod = tvm.IRModule({gv: func})
                image = tvm.ir.save_json(mod)
            elif field == 'image':
                image += ' '
            elif field in header:
                header[field] = {'version': 'rv-order-v1', 'variant': 'G_pre', 'route': ''}[field]
            elif field == 'prefix':
                add[field] = ','.join(sorted(add[field].split(',')))
            else:
                load[field] = rows[0][field]
            try:
                emit(mod, target, image, events, calls, header, rows)
            except Exception as exc:
                assert 'invalid RV' in str(exc)
                rejected['native_' + field] = type(exc).__name__
            else:
                save(WORK/'unrefused.json', dict(field=field, image=digest(image)))
                raise AssertionError(field)
        return emit(*args)

    def forged_receipts(roots, out):
        for key in ('generation', 'missing', 'promote', 'late', 'source', 'tag', 'wrapper'):
            data = deepcopy(out)
            raw = data['unit']
            if key == 'generation':
                data['check']['assignment'] = digest(roots[3]['trial']['shadow']['schedule_before_text'])
            elif key == 'promote':
                data['execution_allowed'] = True
            elif key == 'missing':
                raw['native']['events'].pop()
            elif key == 'source':
                data['root'] = digest(raw)
            else:
                lines = raw['native']['source'].splitlines(True)
                waits = [i for i, s in enumerate(lines) if s.strip().startswith('rvt_sync_i(')]
                if key == 'late':
                    pos = next(i for i, s in enumerate(lines) if s.startswith('  rvt_dma_ld(11,'))
                    lines.insert(pos + 1, lines.pop(waits[1]))
                elif key == 'tag':
                    lines[waits[0]] = '  rvt_sync_i(0, 0);\n'
                else:
                    lines.pop(waits[-1])
                raw['native']['source'] = ''.join(lines)
            data['binding'] = digest([data['root'], raw, data['check']])
            try:
                original_audit(roots, data)
            except ValueError as exc:
                rejected['resigned_' + key] = str(exc)[:90]
            else:
                raise AssertionError(key)
        return original_audit(roots, out)

    with patch.object(producer, '_emit', challenge), patch.object(producer, 'audit', forged_receipts):
        observed, _ = observe('pair', fn, cfg, ordinary)
    assert len(rejected) == 17
    save(WORK/'negative.json', dict(unsupported=unsupported, refused=refusal, cases=rejected,
                                    recovered=observed['late_model_unit']['binding']))

    out = observed['late_model_unit']
    assert out['status'] == 'OBSERVED', out.get('reason', observed['diagnostics'])
    assert out['execution_allowed'] is out['SAFE_TO_RUN'] is False
    assert 'G_pre' not in observed['ordered']
    folder = WORK/'pair'
    shadow = observed['role_comparison']['trial']['shadow']
    for key, file in [('schedule_source', 'role.c'), ('schedule_before_text', 'role_before.tir'),
                      ('schedule_after_text', 'role_after.tir')]:
        (folder/file).write_bytes(shadow[key].encode())
    (folder/'G_late.model.c').write_bytes(out['unit']['native']['source'].encode())
    assert compile_one('off', fn).kernel_source == ordinary


if __name__ == '__main__':
    run()
