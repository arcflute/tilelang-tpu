# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Read the allocated scan SSA independently from C and RV issue records.

Only the fixed-shape, unrolled, one-row-per-lane representation is accepted.
Never fall back to a placement inferred from matrix operands.
"""
import hashlib
import re


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _field(text, key):
    result = re.findall(r'\b' + key + r' = (\d+) : i(?:32|64)', text)
    require(len(result) == 1, "ambiguous or missing " + key)
    return int(result[0])


def _dims(text):
    return [int(x) for x in re.findall(r'%c(\d+)_i32', text.split('{')[0])]


def allocated_path(data, step, copies=1):
    """Return an allocation projection and a per-slice SSA path."""
    require(step in (16, 32, 64) and copies in (1, 2, 4), "allocation geometry")
    text = data.decode()
    cap = _field(text, "lmem_size")
    require(cap == 1 << 18 and cap == _field(text, "bank_bytes")*_field(text, "bank_num"),
            "unknown lane geometry")
    blocks, views, casts, loads, matmuls, products, fills = {}, {}, {}, {}, [], [], []
    for line in text.splitlines():
        match = re.match(r'\s*(%\d+) = ppl\.(sub_)?tensorbe LOCAL (%\d+),', line)
        if match:
            key, sub, parent = match.groups()
            name = re.search(r'ppl.vname = "(\w+)"', line)
            require(name and key not in blocks and key not in views, "SSA binding")
            if sub:
                views[key] = (parent, name[1], _dims(line), _field(line, "align_mode"))
                continue
            life = re.search(r'live_range = \[(\d+), (\d+)\]', line)
            fmt = re.search(r'-> memref<\?x(\w+), 3 : i32>', line)
            require(life and fmt, "missing lifetime or type")
            a, size = _field(line, "address"), _field(line, "size")
            require(size > 0 and a + size <= cap and int(life[1]) < int(life[2]), "allocation bounds")
            blocks[key] = dict(name=name[1], address=a, size=size, shape=_dims(line)[:4],
                               life=[int(life[1]), int(life[2])], dtype=fmt[1])
        code = line.strip().split('{')[0].strip()
        for prefix, target in (("ppl.tiu.cast ", casts), ("ppl.dma.load ", loads)):
            if code.startswith(prefix):
                fields = code[len(prefix):].split(", ")
                require(fields[0] not in target, "ambiguous producer")
                target[fields[0]] = fields[1:]
        if code.startswith("ppl.tiu.fmm2 "):
            matmuls.append(code.split(" ", 1)[1].split(", "))
        if code.startswith("ppl.tiu.arith MUL "):
            products.append(code.split(" ", 2)[2].split(", "))
        if code.startswith("ppl.tiu.set_C "):
            fills.append(code.split(" ", 1)[1].split(", ")[0])
    require(len(matmuls) == 1+64//step and matmuls[0][5] == '%true', "NT history")

    def resolve(key, name, dtype, shape):
        require(key in views, "unbound view")
        parent, _, dims, mode = views[key]
        require(parent in blocks and mode == 1 and dims[:4] == list(shape)
                and dims[-2:] == [0, 0], "rectangular view")
        b = blocks[parent]
        require((b["name"], b["dtype"]) == (name, dtype) and b["address"] % 64 == 0,
                "wrong object or layout")
        return b

    full = [1,64,1,64]
    coef_key = next((i for i, b in blocks.items() if b['name'] == 'coef'), None)
    require(coef_key and len([b for b in blocks.values() if b["name"] == "coef"]) == 1,
            "unique score allocation")
    producer = [m for m in products if m[0] in views and views[m[0]][0] == coef_key]
    require(len(producer) == 1, "full score generation")
    coef = resolve(producer[0][0], 'coef', 'f32', full)
    require(coef['size'] == copies*256 and coef['shape'] == [copies,64,1,64], "score pool")
    require(len(fills) == 1 and views.get(fills[0], ())[:2] == (coef_key, "masked"),
            "mask destination")
    result = []
    for j, fields in enumerate(matmuls[1:]):
        acc, lhs, rhs = fields[:3]
        require(fields[4:9] == ['%false']*4+['%true' if j else '%false'], "NN mode")
        left = resolve(lhs, 'l' if step < 64 else 'lhs', 'f16', (1,64,1,step))
        right = resolve(rhs, 'rhs' if step < 64 else 'x', 'f16', (1,step,1,64))
        out = resolve(acc, 'scan', 'f32', full)
        require(lhs in casts and rhs in loads and casts[lhs][1:] == ['%c0_i32'], "materialization")
        parent, _, dims, mode = views[casts[lhs][0]]
        pitch = max(16, step)
        require(parent == coef_key and mode == 1 and
                dims == [1,64,1,step,pitch,pitch,step,1,4*j*step,0], "score subrange")
        require((left['size'], right['size'], out['size']) ==
                (max(64,2*step),128,256), "lane extent")
        result.append(dict(offset=j*step, left=left, right=right, acc=out))
    return dict(sha256=hashlib.sha256(data).hexdigest(), lane_bytes=cap, coef=coef, slices=result,
                allocations=len(blocks), end=max(b['address']+b['size'] for b in blocks.values()))


def verify_placement(projection, tasks, reads):
    """Require exact correspondence over every iteration of the SSA template."""
    expect = [[task, entry["offset"], *(entry[v]["address"] for v in ("left","right","acc"))]
              for task in tasks for entry in projection["slices"]]
    require(expect == reads, "allocated operand mismatch")
