# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Validate the one-time Taylor table broadcast of the unrolled RV scan.

This independent consumer is for the explicit scan profile only. The
broadcast is checked before passing the ordinary tensor events on. All
three pins must come from outside the candidate projection.
"""
import hashlib
import json
import re

import rv_scan_operands as ops


def _layout(ir, source):
    lines = [line for line in ir.splitlines() if 'ppl.vname = "EXP"' in line]
    ops._check(len(lines) == 1, 'Taylor allocation count')
    key = re.match(r'\s*(%\d+) = ppl.tensorbe LOCAL %\d+, %c1_i32, %c64_i32, '
                   r'%c1_i32, %c10_i32,', lines[0])
    address = re.search(r'address = (\d+) : i64, align_mode = 1 :', lines[0])
    ops._check(key and address and 'size = 64 : i64' in lines[0] and
               '-> memref<?xf32,' in lines[0], 'Taylor allocation type')
    uses = [line for line in ir.splitlines() if 'ppl.tiu.fp_taylor ' in line]
    ops._check(len(uses) == 2 and all(', '+key[1]+', %c10_i32 ' in s for s in uses),
               'Taylor allocation uses')
    args = re.findall(r'rvt_smem_bc\((\w+), EXP_TAYLOR_OFFSET\);', source)
    ops._check(len(args) == source.count('rvt_smem_bc(') == 1, 'Taylor broadcast')
    prelude = source.split('rvt_smem_bc(')[0]
    literals = re.findall(r'int32_t\s+(\w+)\s*=\s*(\d+)\s*;', prelude)
    values = {k: int(v) for k, v in literals}
    fields = re.findall(r'RVT_CFGTR\('+re.escape(args[0])+r',([^;]+?)\);', prelude)
    ops._check(len(fields) == 1 and len(values) == len(literals) and
               'TEEW_E32' in fields[0] and 'HW_ALIGN_LAYOUT' in fields[0] and
               values.get(fields[0].split(',')[-1].split()[0]) == int(address[1]),
               'Taylor placement')
    return values.get(args[0]), int(address[1])


def _binding(rows, reg, addr, count):
    ops._check(type(reg) is int and 8 <= reg < 32 and type(addr) is int and
               0 <= addr <= ops._LANE-64 and addr % 64 == 0, 'Taylor view')
    first = [(0xa40c05b, (1 << 64)-1), (0xe00c05b+128*reg, (ops._F32 << 48)+addr),
             (0xe30c05b+128*reg, 0x100400001000a), (0xeb0c05b+128*reg, 0)]
    ops._check(list(map(tuple, rows[:4])) == first, 'Taylor register generation')
    rest = rows[:3]+rows[4:]
    ops._check(not any(w & ~(31 << 7) == 0xeb0c05b for w, _ in rest), 'Taylor reload')
    events = list(ops._decode(rest))
    readers = [j for j, event in enumerate(events) if event.kind == (172, 96)]
    ops._check(count > 0 and len(readers) == count*2, 'Taylor read count')
    for j in readers:
        right = events[j].right
        ops._check(isinstance(right, ops._View), 'Taylor scalar')
        right.require(ops._F32, (1, 64, 1, 10), addr)
    for event in events[:readers[-1]]:
        v = event.dst
        if event.kind == (225, 40):
            continue
        ops._check(isinstance(v, ops._View), 'unknown destination')
        start = v.base % ops._LANE
        width = 2 if v.tag in (ops._F16, 0x1800) else 4
        ops._check(start+width*v.shape[-1] <= addr or addr+64 <= start,
                   'Taylor table overwritten')
    return rest


def inspect(rows, tasks, step, x_base, source, ir, *, pins):
    """Validate independent C, allocated IR and full reachable command pins."""
    projection = json.dumps(rows, separators=(',', ':')).encode()
    ops._check(tuple(hashlib.sha256(v).hexdigest() for v in (source, ir, projection))
               == tuple(pins), 'artifact identities')
    reg, addr = _layout(ir.decode(), source.decode())
    flow = _binding(rows, reg, addr, len(tasks))
    return ops.inspect_split(flow, tasks, step, x_base,
                             allocation=ops.coefficient_placement(source.decode()))
