# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Finite extractor for the existing Copy/Add C format, not a general C parser.

Only balanced calls, tensor-info initializers and one static serial loop are
recognized. No C is executed. Unrecognized syntax/control stops observation.
"""
import ast
import re
from .rv_evidence import raw_sha


class UnsupportedC(ValueError): pass


def closing(text, start, left='(', right=')'):
    depth = 0
    for i in range(start, len(text)):
        if text[i] == left: depth += 1
        elif text[i] == right:
            depth -= 1
            if depth == 0: return i
    raise UnsupportedC('unbalanced emitted syntax')


def arguments(text):
    fields, begin, depth = [], 0, 0
    for i, c in enumerate(text):
        if c in '({[': depth += 1
        elif c in ')}]': depth -= 1
        elif c == ',' and depth == 0:
            fields.append(text[begin:i].strip()); begin = i + 1
    fields.append(text[begin:].strip())
    return fields


def calls(text):
    # Preserve raw positions. Calls in strings/comments cannot be evidence.
    masked = re.sub(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"', lambda m: ' ' * len(m[0]), text, flags=re.S)
    result = []
    for m in re.finditer(r'\b(rvt_[A-Za-z0-9_]+)\s*\(', masked):
        start = masked.index('(', m.start()); end = closing(masked, start)
        result.append({'name': m[1], 'args': arguments(text[start+1:end]), 'offset': m.start(), 'end': end+1})
    return result


def operation_call(fragment):
    operations = [c for c in calls(fragment) if c['name'] in ('rvt_dma_ld','rvt_dma_st','rvt_dma_cp','rvt_fadd')]
    if len(operations) != 1: raise UnsupportedC('one supported issue per fragment required')
    return operations[0]


def config_calls(fragment):
    return [c for c in calls(fragment) if c['name'] in ('rvt_tr','rvt_gr','rvt_cfg_round_mode','rvt_cfg_satu')]


def _number(expr, env):
    """Arithmetic subset for generated indices; no eval/calls/attribute lookup."""
    tree = ast.parse(expr.strip(), mode='eval').body
    allowed=(ast.Constant,ast.Name,ast.Attribute,ast.Load,ast.BinOp,ast.Add,ast.Sub,ast.Mult)
    if any(not isinstance(n,allowed) for n in ast.walk(tree)):
        raise UnsupportedC('non-arithmetic address expression, including a zero-times-call')
    def visit(n):
        if isinstance(n, ast.Constant) and type(n.value) is int: return n.value
        if isinstance(n, ast.Name) and n.id in env: return env[n.id]
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult)):
            if isinstance(n.op, ast.Mult):
                # Unknown native strides multiplied by literal zero need no
                # invented layout. This parser only handles pure arithmetic.
                if isinstance(n.left, ast.Constant) and n.left.value == 0: return 0
                if isinstance(n.right, ast.Constant) and n.right.value == 0: return 0
            a, b = visit(n.left), visit(n.right)
            return a+b if isinstance(n.op, ast.Add) else a-b if isinstance(n.op, ast.Sub) else a*b
        raise UnsupportedC('unsupported arithmetic/address expression')
    return visit(tree)


def inspect_c(program, code, *, stage_waits=False, wrapper_wait_required=True):
    return _inspect_c(program, code, stage_waits, wrapper_wait_required, {})


def _inspect_c(program, code, stage_waits, wrapper_wait_required, load_registers):
    """Independently relate actual final calls/arguments to IR and native data."""
    bad, gaps, instances = [], [], {}
    result = {'violations': bad, 'obligations': gaps, 'instances': instances, 'structure': 'UNKNOWN'}
    try:
        source = code['source']; records = code['events']
        if code.get('format')!='rv-copy-add-C-v1': raise UnsupportedC('unrecognized C observation format')
        if len(source) > 524288 or len(program['tasks']) > 128: raise UnsupportedC('C observation budget')
        if program['scope']['code_id'] != 'generated-C-sha256:' + raw_sha(source):
            bad.append('actual_C_identity_mismatch')
        functions = {t['origin'].split('/')[0] for t in program['tasks']}
        if len(functions) != 1: raise UnsupportedC('one observed function required')
        fname = next(iter(functions))
        sig = re.search(r'\bvoid\s+' + re.escape(fname) + r'\(([^)]*)\)\s*\{', source)
        if not sig: raise UnsupportedC('function signature unsupported')
        begin = source.index('{', sig.start()); end = closing(source, begin, '{', '}')
        body = source[begin+1:end]
        if re.search(r'\b(if|while|switch|goto|do)\b', body): raise UnsupportedC('unsupported C control')
        params = arguments(sig[1])
        if any(not re.fullmatch(r'global_addr_t\s+[A-Za-z_]\w*', x) for x in params):
            raise UnsupportedC('global argument format')
        param_names = [x.split()[-1] for x in params]
        loops = list(re.finditer(r'for\s*\(int32_t\s+(\w+)\s*=\s*(\d+);\s*\1\s*<\s*(\d+);\s*\+\+\1\)\s*\{', body))
        if len(loops) > 1 or len(re.findall(r'\bfor\s*\(', body)) != len(loops):
            raise UnsupportedC('only one static generated loop supported')
        loop = loops[0] if loops else None
        if loop and not 0 <= int(loop[2]) < int(loop[3]) <= 8: raise UnsupportedC('loop range unsupported')
        lstart, lend = (loop.end()-1, closing(body,loop.end()-1,'{','}')) if loop else (-1,-1)
        initializers, recognized = {}, []
        for m in re.finditer(r'__tilelang_tpu_tensor_info\s+(\w+)\s*=\s*\{', body):
            stop = closing(body,m.end()-1,'{','}')
            fields = {}
            for item in arguments(body[m.end():stop]):
                match = re.fullmatch(r'\.(shape|stride|addr|default_stride)\s*=\s*(.*)',item,re.S)
                if not match: raise UnsupportedC('tensor initializer format')
                fields[match[1]] = match[2].strip()
            if set(fields) != {'shape','stride','addr','default_stride'} or m[1] in initializers:
                raise UnsupportedC('ambiguous tensor identity')
            initializers[m[1]] = (m.start(),fields)
            recognized.append((m.start(),stop+1))
        # Account for EVERY statement in the supported function. Extra scalar
        # address/config writes must not disappear between observed RV calls.
        aligned = {}
        for match in re.finditer(r'\btpu_aligned_stride\s*\(',body):
            stop=closing(body,body.index('(',match.start()))
            aa=arguments(body[body.index('(',match.start())+1:stop])
            root=re.fullmatch(r'&(\w+)\.stride',aa[0]) if aa else None
            if not root or aa!=['&'+root[1]+'.stride','0','&'+root[1]+'.shape','DT_FP16']:
                raise UnsupportedC('unrecognized native stride helper arguments')
            if root[1] in aligned: raise UnsupportedC('repeated native stride initialization')
            aligned[root[1]]=match.start();recognized.append((match.start(),stop+1))
        for cc in calls(body): recognized.append((cc['offset'],cc['end']))
        if loop:recognized.append((loop.start(),loop.end()))
        residue=list(body)
        for lo,hi in recognized:residue[lo:hi]=' '*(hi-lo)
        residue=re.sub(r'/\*.*?\*/|//[^\n]*','', ''.join(residue),flags=re.S)
        if re.sub(r'[\s;{}]','',residue): raise UnsupportedC('unrecognized C statement outside supported calls/initializers')
        def address(tensor, env, depth=0):
            if depth > 8 or tensor not in initializers: raise UnsupportedC('unknown tensor address origin')
            expr = initializers[tensor][1]['addr']
            if re.fullmatch(r'\d+',expr): return ('LMEM',tensor,int(expr),0)
            if expr in param_names: return ('GMEM',param_names.index(expr),0,0)
            m = re.fullmatch(r'(\w+)\.addr(?:\s*\+\s*(.*))?',expr,re.S)
            if not m: raise UnsupportedC('tensor alias format')
            if m[1] not in initializers or initializers[m[1]][0]>=initializers[tensor][0]:
                raise UnsupportedC('tensor alias origin not defined before use')
            space,base,addr,offset = address(m[1],env,depth+1)
            return space,base,addr,offset+(_number(m[2],env) if m[2] else 0)
        # Even unused initializers must stay within the side-effect-free format;
        # masking their text must not hide an arbitrary scalar function call.
        initial_env={loop[1]:int(loop[2])} if loop else {}
        for tensor,(_,fields) in initializers.items():
            address(tensor,initial_env)
            if not fields['shape'].startswith('{'): raise UnsupportedC('tensor shape format')
            if len(arguments(fields['shape'][1:-1]))!=4: raise UnsupportedC('tensor shape rank')
            for item in arguments(fields['shape'][1:-1]): _number(item,initial_env)
            if fields['stride'].startswith('{'):
                for item in arguments(fields['stride'][1:-1]): _number(item,initial_env)
            elif not re.fullmatch(r'\w+\.stride',fields['stride']): raise UnsupportedC('tensor stride format')
            if fields['default_stride'] not in ('true','false') and not re.fullmatch(r'\w+\.default_stride',fields['default_stride']):
                raise UnsupportedC('default stride format')
        operations = [e for e in records if e['kind']=='operation']
        unique = {e['task_id']:e for e in operations}
        if len(unique) != len(operations): bad.append('duplicate_emission_origin')
        spans = {}
        for origin, record in unique.items():
            fragment = record['emitted_c']
            positions = [m.start() for m in re.finditer(re.escape(fragment),body)]
            # Unrolled, slot-reusing Add groups can be byte-identical.
            # Require exact multiplicity and bind each occurrence once, in
            # source order. The IR order and every operand are checked below.
            repeated = [o for o, rec in unique.items() if rec['emitted_c'] == fragment]
            if (not fragment or len(positions) != len(repeated)
                    or (len(positions) > 1 and (loop or record['operation'] != 'tl.tpu.add'))):
                bad.append('fragment_not_uniquely_present:' + origin); continue
            start = positions[repeated.index(origin)]
            spans[origin] = (start, start+len(fragment))
        ordered_spans = sorted(spans.values())
        if any(a[1] > b[0] for a,b in zip(ordered_spans, ordered_spans[1:])):
            bad.append('overlapping_operation_fragments')
        actual_calls = calls(body)
        lane=[c for c in actual_calls if c['name']=='rvt_cfg_lanemask']
        if len(lane)!=1 or lane[0]['args']!=['gdma_get_lane_mask()'] or any(
                cc['offset']<lane[0]['offset'] for cc in actual_calls):
            raise UnsupportedC('unrecognized lane mask setup')
        for call in actual_calls:
            if any(lo <= call['offset'] < hi for lo,hi in spans.values()): continue
            if call['name'] != 'rvt_cfg_lanemask' and not (stage_waits and call['name']=='rvt_sync_i'): bad.append('unmatched_actual_RV_call:' + call['name'])
        wrapper = source[end+1:]
        wrapper_calls = calls(wrapper)
        starts = [c for c in wrapper_calls if c['name']=='rvt_kernel_start']
        waits = [c for c in wrapper_calls if c['name']=='rvt_sync_i']
        invoke = re.search(r'\b'+re.escape(fname)+r'\((.*?)\);',wrapper,re.S)
        expected_waits = 1 if wrapper_wait_required else 0
        if len(starts)!=1 or len(waits)!=expected_waits or len(wrapper_calls)!=1+expected_waits or not invoke:
            raise UnsupportedC('wrapper lifecycle format')
        if not starts[0]['offset'] < invoke.start() or (waits and not invoke.start() < waits[0]['offset']):
            bad.append('wrapper_issue_wait_order')
        if arguments(invoke[1]) != ['api->'+name for name in param_names]: bad.append('wrapper_operand_order')
        # Keep a small explicit wrapper grammar. This is observation of this
        # codegen format, NOT a statement about tag/read-clear/host semantics.
        main=re.search(r'int main_kernel\(const void \* args\)\s*\{',wrapper)
        if not main: raise UnsupportedC('wrapper signature unsupported')
        main_end=closing(wrapper,main.end()-1,'{','}')
        remaining=wrapper[main.end():main_end]
        for cc in starts+waits:
            remaining=remaining.replace(wrapper[cc['offset']:cc['end']],'',1)
        remaining=remaining.replace(invoke[0],'',1)
        remaining=re.sub(r'tpu_kernel_api_main_inner_args_t\s*\*api\s*=\s*\(tpu_kernel_api_main_inner_args_t\*\)args\s*;', '',remaining)
        remaining=re.sub(r'\breturn\s+0\s*;', '',remaining)
        if re.sub(r'[\s;]','',remaining): raise UnsupportedC('unrecognized wrapper statement')
        if starts[0]['args']!=[''] or any(len(w['args'])!=2 for w in waits):
            raise UnsupportedC('wrapper call argument format')
        result['loop'] = {'variable':loop[1], 'minimum':int(loop[2]), 'extent':int(loop[3])-int(loop[2]), 'body_start':lstart, 'body_end':lend} if loop else None
        result['wrapper_wait'] = waits[0] if waits else None
        result['function_body_offset'] = begin+1
        result['wrapper_offset'] = end+1
        result['body_waits'] = [c for c in actual_calls if c['name']=='rvt_sync_i']
        expected_order = []
        origins = sorted(spans,key=lambda k:spans[k][0])
        if loop:
            if any(not (lstart < spans[o][0] < lend) for o in origins): raise UnsupportedC('mixed loop/outside issue order')
            for ordinal in range(int(loop[3])-int(loop[2])):
                for origin in origins:
                    matches=[t['name'] for t in program['tasks'] if t['origin']==origin and len(t['iteration'])==1 and t['iteration'][0][1]==ordinal]
                    if len(matches)!=1: bad.append('C_loop_IR_instance_mismatch')
                    expected_order += matches
        else:
            for origin in origins:
                matches=[t['name'] for t in program['tasks'] if t['origin']==origin and not t['iteration']]
                if len(matches)!=1: bad.append('C_static_IR_instance_mismatch')
                expected_order += matches
        if expected_order != [t['name'] for t in program['tasks']]: bad.append('C_IR_issue_order_mismatch')
        result['issue_order'] = expected_order
        for t in program['tasks']:
            if t['origin'] not in spans: continue
            fragment = body[slice(*spans[t['origin']])]
            op = operation_call(fragment); cfg = config_calls(fragment)
            cs = calls(fragment)
            if len(cs) != len(cfg)+1: raise UnsupportedC('unsupported fragment call')
            if any(x['offset'] >= op['offset'] for x in cfg): bad.append('configuration_after_issue:' + t['name'])
            for cc in cfg:
                if cc['name']=='rvt_cfg_satu' and cc['args']!=['0','false']:
                    raise UnsupportedC('non-default emitted saturation config')
                if cc['name']=='rvt_cfg_round_mode' and cc['args']!=['0']:
                    raise UnsupportedC('non-default emitted rounding config')
            modes = [a['mode'] for a in t['accesses']]
            if t['operation']=='tl.tpu.copy' and modes==[1,2]:
                expected = {('GMEM','LMEM'):'rvt_dma_ld',('LMEM','GMEM'):'rvt_dma_st',('LMEM','LMEM'):'rvt_dma_cp'}.get(tuple(a['space'] for a in t['accesses']))
                operand_regs = list(reversed(op['args']))
            elif t['operation']=='tl.tpu.add' and modes==[2,1,1]:
                expected='rvt_fadd'; operand_regs=op['args']
            else: raise UnsupportedC('unsupported operation/effect ordering')
            if op['name'] != expected or len(operand_regs)!=len(modes): bad.append('instruction_operand_class_mismatch'); continue
            # Fixed-register issue ABI. Sidecar equality alone cannot detect
            # a jointly altered register number or swapped configuration calls.
            ld = str(load_registers.get(t['name'], 9))
            abi = {
                'rvt_fadd': (['10','8','9'], [('rvt_tr','8'),('rvt_tr','9'),('rvt_tr','10'),
                                             ('rvt_cfg_satu','0'),('rvt_cfg_round_mode','0')]),
                'rvt_dma_ld': ([ld,'32'], [('rvt_gr','32'),('rvt_tr',ld)]),
                'rvt_dma_st': (['32','8'], [('rvt_tr','8'),('rvt_gr','32')]),
            }
            if expected in abi and (op['args'], [(v['name'],v['args'][0]) for v in cfg]) != abi[expected]:
                bad.append('fixed_configuration_sequence_mismatch:' + t['name'])
            descriptors = {}
            for c in cfg:
                if c['name'] not in ('rvt_tr','rvt_gr'): continue
                if len(c['args'])!=7 or c['args'][0] in descriptors: raise UnsupportedC('descriptor format/duplicate register')
                descriptors[c['args'][0]]=c
            side = {(e['register'],e['tensor'],e['layout']) for e in t['source']['descriptors']}
            emitted = set()
            for reg,c in descriptors.items():
                tensor = re.fullmatch(r'(\w+)\.addr',c['args'][3])
                if not tensor: raise UnsupportedC('descriptor address expression')
                emitted.add((('TR' if c['name']=='rvt_tr' else 'GR')+reg,tensor[1],c['args'][4]))
            if side != emitted: bad.append('descriptor_sidecar_mismatch:' + t['name'])
            states = {'state:'+('TR' if c['name']=='rvt_tr' else 'GR')+c['args'][0] if c['name'] in ('rvt_tr','rvt_gr') else 'state:CFG:'+c['name'][8:] for c in cfg}
            if states != {s['storage'] for s in t['states']}: bad.append('configuration_state_mismatch:' + t['name'])
            env = {loop[1]:int(loop[2])+t['iteration'][0][1]} if loop else {}
            operands=[]
            metadata=t['source'].get('operand_origins')
            if not metadata or len(metadata)!=len(modes): raise UnsupportedC('missing IR operand origin observation')
            for i,(a,reg,meta) in enumerate(zip(t['accesses'],operand_regs,metadata)):
                if reg not in descriptors: bad.append('undefined_descriptor_operand:' + t['name']); continue
                c=descriptors[reg];tensor=re.fullmatch(r'(\w+)\.addr',c['args'][3])[1]
                if initializers[tensor][0]>=spans[t['origin']][0]+c['offset']:
                    bad.append('descriptor_tensor_defined_after_use')
                if c['args'][1:3] != ['PRECISION(DT_FP16)','FP8TYPE(DT_FP16)']: raise UnsupportedC('descriptor dtype format')
                squeeze=lambda text:re.sub(r'\s+','',text)
                shape_arg='(array4_t){'+','.join('.'+dim+'='+tensor+'.shape.'+dim for dim in 'nchw')+'}'
                if squeeze(c['args'][5])!=shape_arg: bad.append('descriptor_shape_origin_mismatch')
                expected_layout='HW_ALIGN_LAYOUT' if op['name']=='rvt_fadd' else 'FREE_LAYOUT'
                stride_arg='(int*)NULL' if expected_layout=='HW_ALIGN_LAYOUT' else '(int*)&'+tensor+'.stride'
                if c['args'][4]!=expected_layout or squeeze(c['args'][6])!=stride_arg:
                    bad.append('descriptor_layout_or_stride_origin_mismatch')
                space,base,addr,offset=address(tensor,env)
                expected_descriptor='rvt_gr' if space=='GMEM' else 'rvt_tr'
                if c['name']!=expected_descriptor:bad.append('descriptor_address_space_kind_mismatch')
                if space != a['space']: bad.append('operand_address_space_mismatch')
                if a['region'] is None or len(a['region'])!=2: raise UnsupportedC('only static rectangular rank2 supported')
                if space=='LMEM':
                    if offset!=0: raise UnsupportedC('nonzero LMEM view needs exact lane/bank mapping')
                    if base!=meta['data_var'] or addr!=a['native']['address']: bad.append('native_address_or_object_mismatch:' + t['name'])
                    root_fields=initializers[base][1]
                    if (base not in aligned or not initializers[base][0]<aligned[base]<spans[t['origin']][0] or
                            root_fields['stride']!='{0}' or root_fields['default_stride']!='false'):
                        raise UnsupportedC('native stride initialization not observed before use')
                    if tensor!=base and (aligned[base] >= initializers[tensor][0] or initializers[tensor][1]['stride']!=base+'.stride' or
                                         initializers[tensor][1]['default_stride']!=base+'.default_stride'):
                        bad.append('native_view_stride_or_default_mismatch')
                    allocation=[e for e in records if e['kind']=='allocation' and e['buffer']==base]
                    if len(allocation)!=1 or any(int(allocation[0][k])!=a['native'][k] for k in ('address','bytes_per_lane','lanes','alignment','bank_bytes','bank_count')):
                        bad.append('native_allocation_observation_mismatch')
                else:
                    if base!=meta['parameter_index']: bad.append('GMEM_parameter_identity_mismatch')
                    shape=meta['logical_shape']
                    if len(shape)!=2 or any(type(x) is not int for x in shape): raise UnsupportedC('static input shape required')
                    wanted=(a['region'][0][0]*shape[1]+a['region'][1][0])*2
                    if offset!=wanted: bad.append('GMEM_view_offset_mismatch')
                    stride=initializers[tensor][1]['stride']
                    if not stride.startswith('{'): raise UnsupportedC('GMEM view stride format')
                    if ([_number(x,env) for x in arguments(stride[1:-1])]!=[shape[0]*shape[1],shape[1],shape[1],1]
                            or initializers[tensor][1]['default_stride']!='false'):
                        bad.append('GMEM_view_stride_mismatch')
                shape_expr=initializers[tensor][1]['shape']
                if shape_expr.startswith('{'):
                    shape=[_number(x,env) for x in arguments(shape_expr[1:-1])]
                    if shape != [1,a['region'][0][1]-a['region'][0][0],1,a['region'][1][1]-a['region'][1][0]]:
                        bad.append('descriptor_shape_mismatch')
                else: raise UnsupportedC('tensor shape expression')
                operands.append({'index':i,'register':('TR' if c['name']=='rvt_tr' else 'GR')+reg,
                                 'tensor':tensor,'space':space,'base':base,'native_address':addr,'byte_offset':offset,
                                 'layout':c['args'][4], 'descriptor_args':c['args']})
            instances[t['name']]={'call':op,'configurations':cfg,'operands':operands,'span_in_function':spans[t['origin']],
                                  'iteration':t['iteration'],'origin':t['origin']}
    except (UnsupportedC, KeyError, ValueError, TypeError, IndexError) as exc:
        gaps.append('unsupported_C_observation:' + str(exc))
    result['structure']='MISMATCH' if bad else 'UNKNOWN' if gaps else 'MATCHED_SUPPORTED_C_STRUCTURE'
    return result
