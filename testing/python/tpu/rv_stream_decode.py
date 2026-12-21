# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Read serialized, assigned RV test modules without importing TVM or the generator."""
import hashlib
import json


def require(value, key):
    if not value:
        raise ValueError(key)


def decode(image, record):
    require(hashlib.sha256(json.dumps(image, separators=(',', ':')).encode()).hexdigest()
            == record['assigned'], 'serialized module')
    nodes = json.loads(image)['nodes']

    def get(i, kind):
        node = nodes[int(i)]
        require(node['type_key'] == kind, kind)
        return node

    def attr(i, kind):
        return get(i, kind)['attrs']

    def seq(i):
        return get(i, 'Array').get('data', [])

    def integer(i):
        return int(attr(i, 'IntImm')['value'])

    def name(i):
        return get(i, 'runtime.String')['repr_str']

    def desc(i):
        buf = attr(i, 'tir.Buffer')
        var = attr(buf['data'], 'tir.Var')
        pointer = attr(var['type_annotation'], 'PointerType')
        require(buf['dtype'] == attr(pointer['element_type'], 'PrimType')['dtype']
                == 'float16' and integer(buf['elem_offset']) == 0
                and not seq(buf['strides']), 'layout')
        key = name(buf['name'])
        require(name(pointer['storage_scope']) ==
                ('global' if len(key) == 1 else 'shared.dyn'), 'pointer scope')
        return key, list(map(integer, seq(buf['shape']))), int(buf['data'])

    fn, = [row['attrs'] for row in nodes if row['type_key'] == 'tir.PrimFunc']
    m = get(attr(fn['attrs'], 'DictAttrs')['__dict__'], 'Map')
    props = dict(zip(m['keys'], m['data'], strict=True))
    require(len(props) == len(m['keys']) and integer(props['tir.noalias']) == 1, 'attributes')
    assigned = {k.rsplit('.', 1)[1]: integer(v) for k,v in props.items()
                if k.startswith('tilelang.tpu.lmem.address.')}
    require(assigned == record['addresses'], 'address replay')
    for key in ['bank_count', 'capacity', 'bank_size', 'alignment']:
        require(integer(props['tilelang.tpu.lmem.problem.'+key]) == record['problem'][key],
                'geometry')
    width, cols = record['width'], record['cols']
    shape = [record['rows'], cols]
    params = get(fn['buffer_map'], 'Map')['data']
    buffers = dict(zip(params[::2], params[1::2]))
    ids = {}
    for handle, key in zip(seq(fn['params']), 'ABC', strict=True):
        n, size, ptr = desc(buffers[handle])
        require(n == key and size == shape, 'ordered ABI')
        ids[key] = ptr
    sub = record.get('regions', {})
    hierarchical = sub.get('version')=='rv-hierarchy-v2'
    if hierarchical:
        policy = sub['policy']
        ownership = sub['ownership']['tiles']
        index = {g:j for line in ownership for j,g in enumerate(line)}
        require(len(ownership)==policy['cores'] and
                sorted(sum(ownership,[]))==list(range(record['plan']['count'])), 'work items')
        parts = {'U2A':'A','U2B':'B','U4':'ABC','stream':'BC'}.get(policy['pattern'],'')
        separate = parts if policy['separate'] else ''
    i = fn['body']
    for _ in assigned:
        alloc = attr(i, 'tir.Allocate')
        decl = attr(alloc['body'], 'tir.DeclBuffer')
        key, size, ptr = desc(decl['buffer'])
        split = hierarchical and key[0] in separate
        if split:
            require(key[-1] in 'LR', 'independent allocation')
        require(key in assigned and key not in ids and int(alloc['buffer_var']) == ptr
                and alloc['dtype'] == 'float16' and integer(alloc['condition']) == 1
                and list(map(integer, seq(alloc['extents']))) == size == [64, width//2 if split else width],
                'slot')
        ids[key] = ptr
        i = decl['body']
    require(len(set(ids.values())) == len(ids), 'alias')
    plan = record['plan']
    trace = []
    for stmt in seq(attr(i, 'tir.SeqStmt')['seq']):
        call = attr(attr(stmt, 'tir.Evaluate')['value'], 'tir.Call')
        require(get(call['op'], 'Op')['repr_str'] == 'tir.call_extern', 'external')
        ident = get(attr(call['span'], 'Span')['source_name'], 'SourceName')['repr_str']
        require(ident.startswith('rv-stream-'), 'source')
        t = int(ident[len('rv-stream-'):])
        tile, role = divmod(t, 4)
        callee, *args = seq(call['args'])
        require(name(attr(callee, 'tir.StringImm')['value']) ==
                'tl.tpu.' + (record['op'] if role == 2 else 'copy'), 'operation')
        spans = set()
        for region, key, access in zip(args, ('Aa', 'Bb', 'cab', 'cC')[role],
                                       ('12', '12', '211', '12')[role], strict=True):
            reg = attr(region, 'tir.Call')
            require(get(reg['op'], 'Op')['repr_str'] == 'tl.region', 'region')
            ptr, mode, rows, extent = seq(reg['args'])
            load = attr(ptr, 'tir.BufferLoad')
            label, _, var = desc(load['buffer'])
            r, c = map(integer, seq(load['indices']))
            if key.isupper():
                row, col = divmod(tile*width, cols)
                r -= 64*row
                c -= col
            else:
                key = key.upper()
                if hierarchical:
                    if policy['version'] == 3:
                        versions = policy['buffers']
                        require(versions == sub['local']['versions'] and len(versions)==3
                                and all(type(v) is int and 1<=v<=3 for v in versions), 'versions')
                        key += str(index[tile] % versions['ABC'.index(key)])
                    else:
                        key += str(0 if policy['strict'] else index[tile]%2)
                    if key[0] in separate:
                        require(c==0 and integer(extent)==width//2 and label[-1] in 'LR','half slot')
                        key += label[-1]
                        c += width//2 if label[-1]=='R' else 0
                else:
                    key += str(tile % plan['window'] % plan['versions']['ABC'.index(key)])
            n = integer(extent)
            require(key == label and ids[key] == var and load['dtype'] == 'float16'
                    and r == 0 and 0 <= c < c+n <= width and integer(mode) == int(access)
                    and integer(rows) == 64, 'value view')
            spans.add((c,n))
        require(len(spans) == 1, 'operand mismatch')
        trace.append([t,*spans.pop()])
    expected = [[t,0,width] for g in plan['groups'] for t in g]
    if hierarchical:
        expected = [[4*tiles[t//4]+t%4,c,n] for tiles in ownership for t,c,n in sub['events']]
        require(sub['waves']==[expected], 'work-item expansion')
    else:
        expected = sub.get('events', expected)
    require(trace == expected, 'issue sequence')
    return trace
