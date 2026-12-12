# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Read the narrow, straight-line TVM Shadow wire format without TVM.

Only references reachable from the module are authoritative. Local ownership
is derived from Allocate/DeclBuffer and uses, never from an address-table key.
"""
import json
import re

from .rv_contracts import digest
from .rv_mapping_types import wire_equal


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(items):
    result = dict(items)
    need(len(items) == len(result), 'duplicate key')
    return result


def decimal(value):
    need(isinstance(value, str) and re.fullmatch(r'0|[1-9][0-9]{0,18}', value),
         'non-canonical integer')
    return int(value)


class _Graph:
    # The JSON attribute type determines whether a decimal string is a reference.
    scalar = {'dtype', 'buffer_type', 'data_alignment', 'offset_factor',
              'column', 'line', 'end_line', 'end_column', 'default_device_type'}
    kinds = set(('IRModule Map GlobalVar runtime.String tir.PrimFunc Array tir.Var PrimType '
                 'tir.Allocate PointerType IntImm tir.DeclBuffer tir.Buffer tir.SeqStmt '
                 'tir.Evaluate tir.Call tir.StringImm tir.BufferLoad Span SourceName TupleType '
                 'DictAttrs Target TargetKind FuncType SourceMap Op').split())

    def __init__(self, text):
        need(isinstance(text, str) and len(text) <= 4000000, 'serialized IR budget')
        obj = json.loads(text, object_pairs_hook=unique)
        need(set(obj) == {'nodes','root','attrs','b64ndarrays'} and obj['b64ndarrays'] == []
             and obj['attrs'] == {'tvm_version':'0.17.dev0'}, 'unsupported TVM wire format')
        self.nodes = obj['nodes']
        need(type(self.nodes) is list and 1 < len(self.nodes) <= 20000
             and self.nodes[0] == {'type_key':''}, 'bad node table')
        seen, visiting = {0}, set()

        def visit(i, depth):
            need(type(i) is int and 0 <= i < len(self.nodes) and depth < 192, 'bad node reference')
            if i in seen:
                return
            need(i not in visiting, 'cyclic node')
            visiting.add(i)
            node = self.nodes[i]
            kind = node['type_key']
            need(kind in self.kinds, 'unsupported serialized node')
            if kind in ('Array','Map'):
                data = node.get('data', [])
                need(type(data) is list, 'reference list required')
                if 'keys' in node:
                    keys = node['keys']
                    need(kind == 'Map' and type(keys) is list and len(keys) == len(data)
                         and all(type(k) is str for k in keys) and len(keys)==len(set(keys)),
                         'invalid attribute keys')
                elif kind == 'Map':
                    need(len(data)%2==0 and len(set(data[::2]))==len(data)//2, 'invalid object map')
                for j in data:
                    visit(j, depth+1)
            for k, val in node.get('attrs', {}).items():
                if k not in self.scalar and (kind,k) != ('IntImm','value'):
                    visit(decimal(val), depth+1)
            visiting.remove(i)
            seen.add(i)
        self.root = obj['root']
        visit(self.root, 0)
        need(len(seen) == len(self.nodes), 'orphan TVM nodes')

    def node(self, i, kind):
        node = self.nodes[i]
        need(node['type_key']==kind, 'expected '+kind)
        return node

    def attrs(self, i, kind):
        return self.node(i, kind)['attrs']

    def string(self, i, kind='runtime.String'):
        s = self.node(i, kind).get('repr_str','')
        need(type(s) is str, 'expected string')
        return s

    def integer(self, i, dtype='int32'):
        attrs = self.attrs(i, 'IntImm')
        need(attrs['dtype']==dtype, 'IntImm type mismatch')
        return decimal(attrs['value'])

    def array(self, ref):
        return self.node(decimal(ref), 'Array').get('data', [])

    def mapping(self, ref):
        m = self.node(decimal(ref), 'Map')
        return dict(zip(m['keys'],m['data']))

    def function(self):
        root = self.attrs(self.root, 'IRModule')
        functions = self.node(decimal(root['functions']), 'Map')
        need('keys' not in functions, 'function map representation')
        gv, func = functions['data']
        name = self.string(decimal(self.attrs(gv,'GlobalVar')['name_hint']))
        need(self.mapping(root['global_var_map_']) == {name:gv}, 'global function identity')
        fn = self.attrs(func,'tir.PrimFunc')
        keys = self.mapping(self.attrs(decimal(fn['attrs']),'DictAttrs')['__dict__'])
        target = self.attrs(keys['target'],'Target')
        kind = self.attrs(decimal(target['kind']),'TargetKind')
        opts = self.mapping(target['attrs'])
        need(self.string(decimal(kind['name']))=='tpu' and self.string(opts['mcpu'])=='bm1690e'
             and self.string(opts['tpu-programming-model'])=='rv' and self.integer(keys['tir.noalias'],'bool')==1
             and self.string(keys['global_symbol'])==name, 'Shadow target, ABI or alias')
        return fn, keys, name

    def uses(self, fn, facts, tags):
        owners, variables, uses = {}, set(), []
        def buffer(i, local, shape):
            b = self.attrs(i, 'tir.Buffer')
            data = decimal(b['data'])
            var = self.attrs(data,'tir.Var')
            ptr = self.attrs(decimal(var['type_annotation']),'PointerType')
            need(self.string(decimal(ptr['storage_scope'])) == ('shared.dyn' if local else 'global')
                 and b['dtype']=='float16' and not self.array(b['strides'])
                 and self.integer(decimal(b['elem_offset']))==0
                 and [self.integer(t) for t in self.array(b['shape'])]==shape
                 and data not in variables, 'buffer geometry or ownership')
            variables.add(data)
            return data,b
        bindings = self.node(decimal(fn['buffer_map']),'Map')
        need('keys' not in bindings, 'buffer map representation')
        pairs = bindings['data']
        globals_ = dict(zip(pairs[::2],pairs[1::2]))
        params = self.array(fn['params'])
        need(len(globals_)==len(params)==len(facts['parameters']), 'global arity')
        need(len(set(params)) == len(params), 'duplicate ABI parameter')
        for j, v in enumerate(params):
            self.node(v,'tir.Var')
            i = globals_[v]
            buffer(i,False,facts['parameters'][j]['shape'])
            owners[i] = ('GMEM',j)
        body = decimal(fn['body'])
        for j, entry in enumerate(facts['allocations']):
            alloc = self.attrs(body,'tir.Allocate')
            decl = self.attrs(decimal(alloc['body']),'tir.DeclBuffer')
            i = decimal(decl['buffer'])
            shape = [self.integer(t) for t in self.array(alloc['extents'])]
            data,b = buffer(i,True,shape)
            need(data==decimal(alloc['buffer_var']) and alloc['dtype']=='float16'
                 and self.integer(decimal(alloc['condition']),'bool')==1
                 and entry['shape']==shape and self.string(decimal(b['name']))==entry['name'],
                 'native allocation owner')
            owners[i] = ('LMEM',j)
            uses.append([])
            body = decimal(decl['body'])
        stmts = self.array(self.attrs(body,'tir.SeqStmt')['seq'])
        need(len(stmts)==len(facts['operations'])<=32 and (tags is None or len(stmts)==len(tags)), 'sequence length')
        for pos, (stmt,op) in enumerate(zip(stmts,facts['operations'])):
            call = self.attrs(decimal(self.attrs(stmt,'tir.Evaluate')['value']),'tir.Call')
            args = self.array(call['args'])
            need(self.string(decimal(call['op']),'Op')=='tir.call_extern'
                 and self.string(decimal(self.attrs(args[0],'tir.StringImm')['value']))==op['operation']
                 and len(args)==1+len(op['accesses']), 'call identity or arity')
            if tags is not None:
                span = self.attrs(decimal(call['span']),'Span')
                need(self.string(decimal(span['source_name']),'SourceName')==tags[pos], 'source instance')
            for arg, a in zip(args[1:],op['accesses']):
                region = self.attrs(arg,'tir.Call')
                need(self.string(decimal(region['op']),'Op')=='tl.region', 'operand region')
                base, mode, h, w = self.array(region['args'])
                load = self.attrs(base,'tir.BufferLoad')
                lo = [self.integer(t) for t in self.array(load['indices'])]
                space,owner = owners[decimal(load['buffer'])]
                need(len(lo)==2 and wire_equal([space,owner,self.integer(mode)],
                     [a['space'],a['owner'],a['mode']]) and wire_equal(a['region'],
                     [[i,i+self.integer(d)] for i,d in zip(lo,(h,w))]), 'actual operand changed')
                if space=='LMEM':
                    uses[owner].append(pos+1)
        return uses


def read_assignment(text, facts, tags=None, problem_only=False):
    """Read problem, liveness and addresses from a canonical serialized module."""
    graph = _Graph(text)
    fn, keys, name = graph.function()
    need(name==facts['function'], 'function mismatch')
    uses = graph.uses(fn, facts, tags)
    prefix = 'tilelang.tpu.lmem.'
    raw = {k[len(prefix):]:v for k,v in keys.items() if k.startswith(prefix)}
    def integer(k):
        return graph.integer(raw.pop('problem.'+k),'int64')
    problem = {k:integer(k) for k in ('capacity','alignment','bank_count','bank_size','buffer_count')}
    need((problem['capacity'],problem['alignment'],problem['bank_count'],problem['bank_size'])
         ==(262144,64,16,16384), 'unexpected RV native geometry')
    need(0 < len(uses)==problem['buffer_count']<=16, 'slot count')
    problem['buffers'] = []
    addresses = []
    names = set()
    for i,positions in enumerate(uses):
        key = 'buffer.'+str(i)+'.'
        buf = graph.string(raw.pop('problem.'+key+'name'))
        row = dict(name=buf, **{f:integer(key+f) for f in ('size','start','end')})
        h,w = facts['allocations'][i]['shape']
        need(type(h) is int and type(w) is int and min(h,w)>0 and
             row['size']==((h+63)//64)*((w*2+63)//64)*64, 'native padded size')
        need(buf not in names and buf==facts['allocations'][i]['name'] and positions
             and (row['start'],row['end'])==(min(positions),max(positions)+1), 'slot identity or lifetime')
        names.add(buf)
        problem['buffers'].append(row)
        if not problem_only:
            addresses.append(graph.integer(raw.pop('address.'+buf),'int64'))
    edges = integer('edge_count')
    need(edges<=512, 'edge count')
    for i in range(edges):
        for key in ('lhs','rhs','weight'):
            n=integer('edge.'+str(i)+'.'+key)
            need(key=='weight' or n<len(uses), 'edge reference')
    need(all(k.startswith('statistics.') for k in raw), 'unexpected native attribute')
    return problem,addresses


def independent_reservation(problem, limits):
    """Earliest legal aligned start after the preceding slot, in native order."""
    out = []
    end = 0
    a = problem['alignment']
    for b in problem['buffers']:
        candidates = [end]+[hi for _,hi in limits['reserved'] if hi >= end]
        size = b['size']
        start = min(x for x in ((n+a-1)//a*a for n in candidates)
                    if all(x>=hi or x+size<=lo for lo,hi in limits['reserved']))
        out.append(start)
        end = start+size
    return out
