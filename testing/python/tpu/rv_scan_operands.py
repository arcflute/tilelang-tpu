# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Conservative decoder for the experimental unrolled scan reduction.

Input is a projection of register writes along a reachable control path.
The addresses for global operands are disjoint symbolic windows. A match
says nothing about dynamic selection or undocumented operand constraints.
"""


def inspect_split(rows, tasks, step, x_base):
    def ensure(b, text):
        if not b:
            raise ValueError(text)

    ensure(step in (16, 32) and tasks and len(set(tasks)) == len(tasks), "geometry")
    fields = {}
    for index in range(8, 32):
        for code, name in ((0xe00c05b, "base"), (0xe30c05b, "dims")):
            fields[code + 128*index] = (index, name)
    fields.update({0xe20c05b: (32, "base"), 0xe60c05b: (32, "dims")})
    regs = {}

    def operand(i):
        b, d = regs.get((i, "base")), regs.get((i, "dims"))
        ensure(type(b) is int and type(d) is int, "undefined descriptor")
        return b >> 48, b % (1 << 48), tuple((d >> j) & 65535 for j in (48, 32, 16, 0))

    trace = []
    products = []
    history = 0
    depth = 64 // step
    for word, value in rows:
        if word in fields:
            regs[fields[word]] = value
            continue
        group, op = word >> 52, (word >> 20) & 255
        dst, lhs, rhs = ((word >> j) & 31 for j in (47, 39, 7))
        if not group:
            continue
        if group == 170 and op == 44:
            trace.append(("cast", operand(dst), operand(lhs)))
        elif group == 224:
            trace.append(("load", operand(dst), operand(32)))
        elif group == 165 and op == 60:
            history += 1
            trace.clear()
        elif group == 165:
            task_index, i = divmod(len(products), depth)
            ensure(task_index < len(tasks) and history == task_index+1, "task index")
            ensure(len(trace) >= 2, "no materialization")
            cast, load = trace[-2:]
            ensure(cast[0] == "cast" and load[0] == "load", "producer order")
            left, right, out = operand(lhs), operand(rhs), operand(dst)
            ensure(cast[1] == left and load[1] == right, "wrong local generation")
            ensure(left[2] == (1, 64, 1, step) and right[2] == (1, step, 1, 64), "shape")
            ensure(left[0] == right[0] == 0x1000 and out[0] == 0x2000
                   and out[2] == (1, 64, 1, 64), "compact operand")
            regions = []
            for arg, size in ((left, step*2), (right, 128), (out, 256)):
                start = arg[1]
                ensure(start % 64 == 0 and start+size <= 1 << 18, "local base")
                ensure(all(b <= start or start+size <= a for a, b in regions), "overlap")
                regions.append((start, start+size))
            offset = i*step
            ensure(cast[2][0] == 0x2000 and cast[2][2] == left[2], "score shape")
            ensure(load[2] == (0x1010, x_base+128*(64*tasks[task_index]+offset),
                               right[2]), "global x slice")
            ensure(op == (56 if not i else 100), "accumulation")
            if not i:
                origin, acc = cast[2][1], out
            ensure(origin+4*offset == cast[2][1] and out == acc, "source or destination")
            products.append([tasks[task_index], offset, left[1], right[1], acc[1]])
            trace.clear()
        else:
            trace.clear()
    ensure(history == len(tasks) and len(products) == depth*len(tasks), "coverage")
    return products
