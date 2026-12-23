# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Consume statically expanded K16 controls with explicit FP32 partial sums."""
import hashlib
import json
import re

import rv_scan_operands as o
import rv_scan_table as table
from rv_scan_allocation import _dims, _field, require


def regions(ir):
    text = ir.decode()
    require(_field(text, "lmem_size") == o._LANE, "local capacity")
    shapes = {"coef": (64, 64, 32), "scan": (64, 64, 32)}
    for i in range(4):
        shapes.update({f"partial{i}": (64, 64, 32), f"left{i}": (64, 16, 16),
                       f"right{i}": (16, 64, 16)})
    result = {}
    for line in text.splitlines():
        if ' = ppl.tensorbe LOCAL ' not in line:
            continue
        name = re.search(r'ppl.vname = "(\w+)"', line)
        if not name or name[1] not in shapes:
            continue
        key = name[1]
        c, w, bits = shapes[key]
        start = _field(line, 'address')
        size = _field(line, 'size')
        require(key not in result and _dims(line)[:4] == [1, c, 1, w] and
                f'memref<?xf{bits},' in line and _field(line, 'align_mode') == 1 and
                start % 64 == 0 and start+size <= o._LANE and
                size == max(64, w*bits//8), "partial allocation")
        result[key] = start
    require(result.keys() == shapes.keys(), "incomplete SSA regions")
    return result


def _task(seq, task, x_base, slots, depth):
    require([x.kind for x in seq[:109]] == o._PREFIX+[o._MOVE]*64 and
            [x.kind for x in seq[-6:]] == o._TAIL, "scan boundary")
    coef = o._origin(seq, task, x_base, 16, slots['coef'])
    seed = seq[108]
    require(seed.left == 0x2000000000000000 and seed.mode == (0, 0), "initial FP32 zero")
    acc = seed.dst.require(o._F32, o._FULL, slots['scan'])
    pending = []
    anchors = [seq[i].dst for i in (7, 27, 11)]
    o._distinct(coef, acc, *anchors)
    first = 109
    prepared = 0
    for i in range(4):
        while prepared < min(4, i+depth):
            j = prepared
            left, right = seq[first:first+2]
            require(left.kind == o._CAST and left.mode == (0, 1) and right.kind == o._READ,
                    "prepare left and right")
            left.left.require(o._F32, (1, 64, 1, 16))
            o._check_slice(coef, left.left, 16*j, 16)
            require(left.left.definition > seq[108].pos, "stale slice descriptor")
            right.global_view.require(o._GM, (1, 16, 1, 64), x_base+128*(64*task+16*j))
            a = left.dst.require(o._F16, (1, 64, 1, 16), slots[f'left{j}'])
            b = right.dst.require(o._F16, (1, 16, 1, 64), slots[f'right{j}'])
            pending += [a, b]
            o._distinct(coef, acc, *anchors, *pending)
            first += 2
            prepared += 1
        mul, plus = seq[first:first+2]
        require(mul.kind == (165, 56) and plus.kind == o._ADD and
                mul.mode == plus.mode == (0, 0), "ordered partial")
        mul.left.same(pending[0])
        mul.right.same(pending[1])
        value = mul.dst.require(o._F32, o._FULL, slots[f'partial{i}'])
        o._distinct(coef, acc, value, *anchors, *pending)
        plus.left.same(acc)
        plus.right.same(value)
        plus.dst.same(acc)
        del pending[:2]
        first += 2
    require(not pending and first+6 == len(seq), "partial lifetime")
    bc, residual, total, combine, cast, store = seq[first:]
    require(all(x.mode == (0, 0) for x in (bc, residual, total, combine)) and
            cast.mode == (0, 1), "tail modes")
    bc.left.same(anchors[2])
    bc.dst.require(o._F32, o._COLUMN)
    residual.left.same(anchors[0])
    residual.right.require(o._FREE, o._FULL, bc.dst.base)
    require(residual.right.strides == (16 << 32, 1 << 32), "broadcast stride")
    o._live(seq, first-1, first+2)
    o._live(seq, first+1, first+3)
    total.left.same(anchors[1])
    total.right.same(acc)
    combine.left.same(total.dst.require(o._F32, o._FULL))
    combine.right.same(residual.dst.require(o._F32, o._FULL))
    cast.left.same(combine.dst.require(o._F32, o._FULL))
    store.right.same(cast.dst.require(o._F16, o._FULL))
    store.global_view.require(o._GM, o._FULL, x_base+(6 << 28)+128+8192*task)


def inspect(rows, tasks, x_base, source, ir, *, depth, pins):
    """One task issue order and all panel generations, separately for each rank."""
    require(type(depth) is int and depth in (1, 2) and len(set(tasks)) == len(tasks)
            and all(type(t) is int and 0 <= t < 2048 for t in tasks)
            and type(x_base) is int and 1 << 28 <= x_base <= (1 << 48)-(7 << 28)
            and x_base % 128 == 0, "domain")
    payload = json.dumps(rows, separators=(',', ':')).encode()
    require(tuple(hashlib.sha256(v).hexdigest() for v in (source, ir, payload))
            == tuple(pins), "profile identity")
    slots = regions(ir)
    require(slots['coef'] == o.coefficient_placement(source.decode()), "producer")
    reg, addr = table._layout(ir.decode(), source.decode())
    events = list(o._decode(table._binding(rows, reg, addr, len(tasks))))
    require(len(events) == 131*len(tasks), "path length")
    for index, task in enumerate(tasks):
        _task(events[131*index:131*(index+1)], task, x_base, slots, depth)
    return slots
