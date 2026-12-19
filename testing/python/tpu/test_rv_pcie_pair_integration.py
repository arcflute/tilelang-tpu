# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Use only with the CPU compiler bootstrap. Never builds or loads a device module."""
from copy import deepcopy
from unittest.mock import patch

from test_rv_desc_integration import WORK, options, make, compile_one, save
from tilelang.engine import rv_pcie_pair as emit, rv_pcie_pair_check as check
from tilelang.engine.rv_contracts import digest


def request():
    return dict(options(32832, compare=False), pcie_pair_study=dict(
        version=check.VERSION, purpose=check.PURPOSE, domain='synthetic_test',
        late_writes_preserve_dma=True, no_async_config_writers=True, numeric_state_disjoint=True))


def run():
    import tvm
    import json
    from tilelang.engine.rv_pcie_ir import PairIR

    cfg = request()
    fn = make(2)
    ordinary = compile_one('off', fn).kernel_source
    failures = {}

    def compile_pair(label, params):
        result = compile_one(label, fn, rv_taskgraph='explain', rv_mixed_preview=params)
        assert result.kernel_source == ordinary
        return result.rv_analysis

    def reject(label, call):
        try:
            call()
        except (ValueError, RuntimeError, tvm.error.TVMError) as exc:
            failures[label] = str(exc).splitlines()[-1][:120]
        else:
            raise AssertionError('unexpected acceptance ' + label)

    for key, value in [('purpose', 'cmodel'), ('no_async_config_writers', 1)]:
        bad = deepcopy(cfg)
        bad['pcie_pair_study'][key] = value
        item = compile_pair(key, bad)['mixed_preview']['pcie_pair']
        assert item['status'] == 'UNSUPPORTED' and 'units' not in item

    with patch.object(emit, 'inspect', side_effect=ValueError('injected refusal')):
        refused = compile_pair('refused', cfg)['mixed_preview']['pcie_pair']
        assert refused['status'] == 'INVALID' and 'units' not in refused, refused

    direct, audit = emit._emit, emit.audit

    def challenge(mod, target, image, events, calls, header, rows):
        if header['variant'] == 'S_desc':
            old = tvm._ffi.get_global_func('target.describe.tilelang_rv_first_pair_test_v1')
            prior = dict(header, version='rv-order-v2')
            del prior['purpose']
            result = old(mod, target, image, *(tvm.runtime.convert(x)
                         for x in (events, calls, prior, rows)))
            (WORK/'prior.c').write_text(str(result['source']))
        if header['variant'] == 'G_late':
            doc = json.loads(image)
            seq = next(n['attrs'] for n in doc['nodes'] if n['type_key'] == 'tir.SeqStmt')
            body = doc['nodes'][int(seq['seq'])]['data']
            pair_rank, = (i for i, row in enumerate(rows) if row['step'] == 'late')
            body[pair_rank:pair_rank+2] = reversed(body[pair_rank:pair_rank+2])
            reject('stale_order', lambda: PairIR(json.dumps(doc)).read('assigned'))
            for fault in ('scope', 'element'):
                doc = json.loads(image)
                nodes = doc['nodes']
                alloc = next(n['attrs'] for n in nodes if n['type_key'] == 'tir.Allocate')
                var = nodes[int(alloc['buffer_var'])]['attrs']
                ptr = nodes[int(var['type_annotation'])]['attrs']
                if fault == 'scope':
                    nodes[int(ptr["storage_scope"])]["repr_str"] = "global"
                else:
                    nodes[int(ptr['element_type'])]['attrs']['dtype'] = 'float32'
                altered = json.dumps(doc)
                reject(fault, lambda: PairIR(altered).read('assigned'))
            for kind in ('purpose', 'version', 'variant', 'capacity', 'image', 'omit',
                         'prefix', 'tr', 'wrong_call', 'serial', 'old'):
                h, ix, args, m, text = dict(header), deepcopy(rows), list(calls), mod, image
                first, = (r for r in ix if r['step'] == 'late')
                join, = (r for r in ix if r['step'] == 'join')
                if kind in h:
                    h[kind] = 'invalid'
                elif kind == 'capacity':
                    gv, = m.get_global_vars()
                    m = tvm.IRModule({gv: m[gv].with_attr('tilelang.tpu.lmem.problem.capacity',
                                                         tvm.tir.IntImm('int64', 64))})
                    text = tvm.ir.save_json(m)
                elif kind == 'image':
                    text += ' '
                elif kind == 'omit':
                    ix.pop()
                elif kind == 'prefix':
                    join['prefix'] = ','.join(sorted(join['prefix'].split(',')))
                elif kind == 'tr':
                    first['tr'] = '9'
                elif kind == 'wrong_call':
                    args[0], args[1] = args[1], args[0]
                elif kind == 'serial':
                    h['variant'] = 'S_desc'
                elif kind == 'old':
                    old = tvm._ffi.get_global_func('target.describe.tilelang_rv_late_model_test_v1')
                    reject(kind, lambda: old(m, target, text, *(tvm.runtime.convert(x)
                                            for x in (events, args, h, ix))))
                    continue
                reject(kind, lambda: direct(m, target, text, events, args, h, ix))
        return direct(mod, target, image, events, calls, header, rows)

    def tamper(roots, item):
        for cause in ('source_stage', 'address'):
            clone = deepcopy(roots)
            if cause == 'address':
                clone[3]['trial']['shadow']['actual_addresses'][2] = 0
            else:
                clone[-1][0] = '{}'
                clone[0]['allocation_use_index']['stages']['input']['ir_digest'] = digest('{}')
            edited = deepcopy(item)
            edited['root'] = digest(clone)
            edited['binding'] = digest([edited['root'], edited['units'], edited['check']])
            reject(cause, lambda: audit(clone, edited))
        for key in ('B0', 'C0', 'drain', 'overwrite', 'exchange', 'tr', 'stride', 'rounding', 'operands', 'wrapper', 'source'):
            edited = deepcopy(item)
            units = edited['units']
            u = units['G_late']
            if key == 'exchange':
                s = units['S_desc']
                u['instructions'], s['instructions'] = s['instructions'], u['instructions']
            elif key in ('B0', 'C0', 'drain'):
                lines = u['native']['source'].splitlines(True)
                waits = [i for i, line in enumerate(lines) if 'rvt_sync_i(' in line]
                del lines[waits[{'B0': 1, 'C0': 2, 'drain': -1}[key]]]
                u['native']['source'] = ''.join(lines)
            elif key == 'source':
                edited['root'] = '0'*64
            else:
                a, b = {'overwrite': ('32768', '0'), 'tr': ('(11,', '(9,'), 'stride': ('256, 64, 64', '256, 32, 64'),
                        'rounding': ('rvt_cfg_round_mode(0)', 'rvt_cfg_round_mode(1)'),
                        'operands': ('10, 8, 9', '10, 9, 8'),
                        'wrapper': ('TPUKERNEL_FUNC_REGISTER(main_kernel)', '')}[key]
                text = u['native']['source']
                assert a in text
                u['native']['source'] = text.replace(a, b)
            edited['binding'] = digest([edited['root'], units, edited['check']])
            reject('receipt_' + key, lambda: audit(roots, edited))
        return audit(roots, item)

    with patch.object(emit, '_emit', challenge), patch.object(emit, 'audit', tamper):
        graph = compile_pair('pair', cfg)
    m = graph['mixed_preview']
    pair = m['pcie_pair']
    assert pair['status'] == 'OBSERVED' and len(failures) == 27, (pair.get('reason'), failures)
    assert pair['SAFE_TO_RUN'] is pair['execution_allowed'] is False
    save(WORK/'negative.json', failures)
    folder = WORK/'pair'
    folder.mkdir()
    save(folder/'analysis.json', graph)
    for label, unit in pair['units'].items():
        (folder/(label+'.pcie.c')).write_bytes(unit['native']['source'].encode())
    (folder/'R.c').write_bytes(ordinary.encode())
    assert compile_one('off-again', fn).kernel_source == ordinary


if __name__ == '__main__':
    run()
