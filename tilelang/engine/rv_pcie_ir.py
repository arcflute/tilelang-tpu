# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Read the original, lowered and allocated N2 modules without importing TVM."""
from .rv_contracts import digest
from .rv_native_facts import _Graph, decimal, need


class PairIR(_Graph):
    kinds = _Graph.kinds | {'tir.BlockRealize', 'tir.Block', 'tir.For', 'tir.Mul',
                             'Range', 'tir.BufferRegion'}
    # Only serial loops (kind 0) are accepted. Target.kind remains a node reference.

    def pointer(self, buffer, local):
        b = self.attrs(buffer, 'tir.Buffer')
        data = decimal(b['data'])
        var = self.attrs(data, 'tir.Var')
        ptr = self.attrs(decimal(var['type_annotation']), 'PointerType')
        element = self.attrs(decimal(ptr['element_type']), 'PrimType')
        scope = 'shared.dyn' if local else 'global'
        need(self.string(decimal(ptr['storage_scope'])) == scope, 'pointer scope')
        need(var['dtype'] == 'handle' and element['dtype'] == b['dtype'] == 'float16',
             'pointer element')
        need([self.integer(j) for j in self.array(b['shape'])] == [4, 32 if local else 64]
             and not self.array(b['strides']) and self.integer(decimal(b['elem_offset'])) == 0,
             'non-contiguous buffer')
        return data

    def read(self, phase):
        module = self.attrs(self.root, 'IRModule')
        _, index = self.node(decimal(module['functions']), 'Map')['data']
        fn = self.attrs(index, 'tir.PrimFunc')
        args = self.array(fn['params'])
        data = self.node(decimal(fn['buffer_map']), 'Map')['data']
        bindings = dict(zip(data[::2], data[1::2]))
        params = [bindings[i] for i in args]
        need(len(set(params)) == len(bindings) == len(params) == 3, 'argument count')
        variables = [self.pointer(b, False) for b in params]
        locals_ = []
        body = decimal(fn['body'])
        loops = []
        while self.nodes[body]['type_key'] != 'tir.SeqStmt':
            kind = self.nodes[body]['type_key']
            item = self.attrs(body, kind)
            if kind == 'tir.BlockRealize':
                need(phase == 'input' and not self.array(item['iter_values'])
                     and self.integer(decimal(item['predicate']), 'bool') == 1, 'block')
                item = self.attrs(decimal(item['block']), 'tir.Block')
                need(item['init'] == '0' and not self.array(item['match_buffers']), 'alias')
                locals_.extend(self.array(item['alloc_buffers']))
            elif kind == 'tir.For':
                need(item['thread_binding'] == item['kind'] == '0'
                     and self.integer(decimal(item['min'])) == 0, 'non-serial loop')
                loops.append((item['loop_var'], self.integer(decimal(item['extent']))))
            else:
                need(kind == 'tir.Allocate' and phase != 'input', 'unexpected statement')
                decl = self.attrs(decimal(item['body']), 'tir.DeclBuffer')
                b = decimal(decl['buffer'])
                need(self.pointer(b, True) == decimal(item['buffer_var'])
                     and self.integer(decimal(item['condition']), 'bool') == 1
                     and item['dtype'] == 'float16'
                     and [self.integer(j) for j in self.array(item['extents'])] == [4, 32],
                     'allocation mismatch')
                locals_.append(b)
                item = decl
            body = decimal(item['body'])
        local_count = 4 if phase == 'assigned' else 3
        need(len(locals_) == local_count
             and len(set(variables + [self.pointer(i, True) for i in locals_])) == 3 + local_count,
             'buffer ownership')
        extents = {'input': [1, 2], 'before_address': [2], 'after_address': [2], 'assigned': []}
        need([n for _, n in loops] == extents[phase], 'tile loop')
        ops = []
        columns = []
        for stmt in self.array(self.attrs(body, 'tir.SeqStmt')['seq']):
            call = self.attrs(decimal(self.attrs(stmt, 'tir.Evaluate')['value']), 'tir.Call')
            tag, *regions = self.array(call['args'])
            op = self.string(decimal(self.attrs(tag, 'tir.StringImm')['value']))
            need(self.string(decimal(call['op']), 'Op') == 'tir.call_extern'
                 and op in ('tl.tpu.add', 'tl.tpu.copy'), 'extern')
            operands = []
            for r in regions:
                region = self.attrs(r, 'tir.Call')
                base, mode, h, w = self.array(region['args'])
                use = self.attrs(base, 'tir.BufferLoad')
                b = decimal(use['buffer'])
                row, col = self.array(use['indices'])
                need(self.string(decimal(region['op']), 'Op') == 'tl.region'
                     and use['dtype'] == 'float16' and self.integer(row) == 0
                     and (self.integer(h), self.integer(w)) == (4, 32), 'region')
                if b in locals_:
                    need(self.integer(col) == 0, 'local offset')
                elif loops:
                    mul = self.attrs(col, 'tir.Mul')
                    need(mul['a'] == loops[-1][0] and self.integer(decimal(mul['b'])) == 32,
                         'tile offset')
                else:
                    columns.append((params.index(b), self.integer(col)))
                operands.append(((params + locals_).index(b), self.integer(mode)))
            ops.append((op, operands))
        if phase != 'assigned':
            copy = 'tl.tpu.copy'
            need(ops == [(copy, [(0, 1), (3, 2)]), (copy, [(1, 1), (4, 2)]),
                         ('tl.tpu.add', [(5, 2), (3, 1), (4, 1)]), (copy, [(5, 1), (2, 2)])],
                 'input value flow')
        else:
            self.function()  # Also validates target, global symbol and noalias.
            # Derive the two producer/consumer chains from argument roles.
            # A right-hand column load is the only task pulled forward.
            need(columns == [(0, 0), (1, 0), (0, 32), (2, 0), (1, 32), (2, 32)],
                 'assigned column order')
            a, b, next_a, result = range(len(params), len(params) + len(locals_))
            copy, add = 'tl.tpu.copy', 'tl.tpu.add'

            def tile(left):
                return [(copy, [(0, 1), (left, 2)]), (copy, [(1, 1), (b, 2)]),
                        (add, [(result, 2), (left, 1), (b, 1)]),
                        (copy, [(result, 1), (2, 2)])]

            first, second = tile(a), tile(next_a)
            expected = first[:2] + second[:1] + first[2:] + second[1:]
            need(ops == expected, 'assigned value flow')
        return ops


def read_stages(images, trusted, assigned):
    stages = ('input', 'before_address', 'after_address')
    need(len(images) == len(stages), 'source count')
    ops = [PairIR(image).read(k) for k, image in zip(stages, images)]
    need(ops[0] == ops[1] == ops[2] and all(
        digest(image) == trusted[k]['ir_digest'] for k, image in zip(stages, images)), 'source stages')
    return PairIR(assigned).read('assigned')
