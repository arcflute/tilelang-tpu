# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Experimental standalone causal scan. No registration in normal lowering."""
from .rv_stream_plan import require


def scan_plan(shape, ranks, policy="block", step=16, pipeline=False, compact=False):
    """Task index = ((batch * chunks) + chunk) * heads + head."""
    b, c, h = shape
    require(all(type(v) is int and v > 0 for v in (b, c, h, ranks, step))
            and ranks in (1, 2, 4) and step in (16, 32, 64)
            and policy in ("block", "cycle", "pairs") and b*c*h <= 2048
            and type(pipeline) is bool and type(compact) is bool, "scan geometry")
    t = b*c*h
    shared = b*c if compact else t
    dims = (("cb", 64*shared, 64), ("x", 64*t, 64), ("dt", t, 64),
            ("dA_cumsum", t, 64), ("C", 64*shared, 128), ("prev_states", 64*t, 128),
            ("D", t, 1), ("out", 64*t+2, 64))
    abi = [dict(name=name, offset=i*8, rows=rows, stride=w, bytes=2*rows*w)
           for i, (name, rows, w) in enumerate(dims)]
    owners = [[] for _ in range(ranks)]
    for task in range(t):
        if policy == "block":
            rank = task*ranks//t
        else:
            rank = (task//(2 if policy == "pairs" else 1)) % ranks
        owners[rank].append(task)

    nodes = []
    def issue(kind, parents, k, end):
        nodes.append(dict(kind=kind, args=parents, start=k, end=end))
        return len(nodes)-1

    state = issue("history_nt", ["C", "prev_states"], 0, 128)
    hist = issue("decay", [state, "dA_cumsum"], 0, 64)
    scan = None
    for k in range(0, 64, step):
        score = issue("causal_score", ["cb", "dt", "dA_cumsum"], k, k+step)
        deps = [score, "x"] + ([] if scan is None else [scan])
        scan = issue("scan_nn", deps, k, k+step)
    y = issue("residual", [hist, scan, "x", "D"], 0, 64)
    issue("round_store", [y], 0, 64)
    return dict(abi=abi, shape=list(shape), ranks=ranks, policy=policy, owners=owners,
                step=step, compact=compact, pipeline=pipeline, nodes=nodes,
                operands=[dict(version=k//step, coeff_columns=[k,k+step],
                               x_rows=[k,k+step], x_pitch_bytes=128,
                               placement="separate" if step<64 else "full")
                          for k in range(0,64,step)])


def reduction_control(shape, ranks, *, pipeline, explicit=False):
    """K16 control with a serial task loop and an independent schedule on K.

    The causal matrix is prepared once. Each reduction step reads one
    contiguous x segment, rounds its matching coefficients, accumulates
    one partial product in FP32, and releases the temporaries. The task
    loop has a separate read of x for the residual.
    """
    p = scan_plan(shape, ranks, policy="block", step=16)
    p["reduction"] = dict(pipeline=pipeline, parts=[
        dict(left=i-1, right="x", start=n["start"], end=n["end"],
             owner=i, version=j) for j, (i, n) in
        enumerate((i, n) for i, n in enumerate(p["nodes"]) if n["kind"] == "scan_nn")])
    require(type(explicit) is bool, "explicit issue choice")
    if explicit:
        # Separate SSA objects for both sides. Never reuse an incoming
        # panel until its partial has been consumed.
        look = int(pipeline)
        events = []
        ready = 0
        for i in range(len(p["reduction"]["parts"])):
            while ready <= min(i+look, 3):
                events.append(["prepare", ready])
                ready += 1
            events.append(["consume", i])
        p["reduction"]["issues"] = events
    check_scan(p)
    return p


def check_scan(plan):
    """Reconstruct every slice, rank, input pitch, reduction and guard."""
    b, c, h = plan["shape"]
    count = plan.get("score_slots", 1)
    require(type(count) is int and count in (1, 2, 4)
            and (count == 1 or not (plan["pipeline"] or plan["compact"] or
                                   plan.get("reduction") or plan["step"] == 64)),
            "score allocation control")
    total = b*c*h
    r = plan["ranks"]
    require(type(r) is int and r in (1, 2, 4) and len(plan["owners"]) == r
            and 0 < total <= 2048, "rank")
    require(plan["policy"] in ("block", "cycle", "pairs"), "policy")
    for rank, tasks in enumerate(plan["owners"]):
        if plan["policy"] == "block":
            want = list(range((total*rank+r-1)//r, (total*(rank+1)+r-1)//r))
        else:
            length = 1 if plan["policy"] == "cycle" else 2
            want = [u for k in range(rank*length, total, r*length)
                    for u in range(k, min(k+length, total))]
        require(tasks == want and all(type(i) is int for i in tasks), "owner")
    names = ["cb", "x", "dt", "dA_cumsum", "C", "prev_states", "D", "out"]
    require([a["name"] for a in plan["abi"]] == names, "operand")
    for i, arg in enumerate(plan["abi"]):
        count = b*c if plan["compact"] and i in (0, 4) else total
        rows = count*(1 if i in (2, 3, 6) else 64) + 2*(i == 7)
        stride = 1 if i == 6 else 128 if i in (4, 5) else 64
        require((arg["offset"], arg["rows"], arg["stride"], arg["bytes"]) ==
                (8*i, rows, stride, 2*rows*stride), "span")
    nodes = plan["nodes"]
    step = plan["step"]
    require(step in (16, 32, 64) and len(nodes) == 4+128//step, "extent")
    require(all(type(d) is int and d > 0 for d in (b,c,h,step))
            and type(plan["compact"]) is bool and type(plan["pipeline"]) is bool,
            "scan types")
    records = plan.get("operands")
    require(type(records) is list and len(records)==64//step, "missing scan operands")
    for i, row in enumerate(records):
        span = [i*step,(i+1)*step]
        require(row == dict(version=i, coeff_columns=span, x_rows=span, x_pitch_bytes=128,
                            placement="full" if step==64 else "separate")
                and all(type(x) is int for x in [row["version"],*row["coeff_columns"],
                                                 *row["x_rows"]]), "operand coverage")
    if "reduction" in plan:
        schedule = plan["reduction"]
        require(not plan["pipeline"] and not plan["compact"] and step == 16
                and plan["policy"] == "block" and type(schedule["pipeline"]) is bool,
                "reduction loop")
        require(set(schedule) in ({"parts", "pipeline"}, {"parts", "pipeline", "issues"}),
                "unknown reduction policy")
        if "issues" in schedule:
            produced = retired = 0
            for action, i in schedule["issues"]:
                require(type(i) is int and 0 <= i < 4, "panel index")
                if action == "prepare":
                    require(i == produced and i <= retired+int(schedule["pipeline"]),
                            "live panel bound")
                    produced += 1
                else:
                    require(action == "consume" and i == retired and
                            produced == min(4, retired+1+int(schedule["pipeline"])),
                            "partial order")
                    retired += 1
            require(produced == retired == 4, "missing reduction")
        require(schedule["parts"] == [
            dict(left=2*j+2, right="x", start=16*j, end=16*(j+1), owner=2*j+3,
                 version=j) for j in range(4)], "partial product mapping")
    required = [("history_nt", ["C", "prev_states"], 0, 128),
                ("decay", [0, "dA_cumsum"], 0, 64)]
    for i in range(64//step):
        s = 2*i+2
        required.extend([("causal_score", ["cb", "dt", "dA_cumsum"], i*step, (i+1)*step),
                         ("scan_nn", [s, "x"] + ([s-1] if i else []), i*step, (i+1)*step)])
    required += [("residual", [1, len(nodes)-3, "x", "D"], 0, 64),
                 ("round_store", [len(nodes)-2], 0, 64)]
    require([(v["kind"], v["args"], v["start"], v["end"]) for v in nodes] == required, "scan chain")


def reserve_score_rows(plan, copies):
    """Change only the allocation extent for a static placement control."""
    from copy import deepcopy
    new = deepcopy(plan)
    new['score_slots'] = copies
    check_scan(new)
    return new


def lower_scan(plan, entry):
    """Lower packed buffers to one experimental PPL kernel, no runtime calls."""
    import re
    check_scan(plan)
    require(re.fullmatch(r'[a-z][a-z0-9]{3,12}', entry), 'entry')
    names = [v['name'] for v in plan['abi']]
    params = ', '.join('fp16* p_'+n for n in names)
    r = plan['ranks']
    t = sum(map(len, plan['owners']))
    lines = ['#include "ppl.h"', '#include "ppl_wrapper_func.h"', 'using namespace ppl;',
             f'__KERNEL__ void {entry}({params}) {{', f'ppl::set_core_num({r});',
             'int rank = ppl::get_core_index();', f'if (rank >= {r}) return;']
    emit = lines.append
    for entry_arg in plan['abi']:
        n, h, w = (entry_arg[k] for k in ('name', 'rows', 'stride'))
        emit(f'dim4 gd_{n} = {{1,{h},1,{w}}};')
        emit(f'auto g_{n} = gtensor<fp16>(gd_{n}, GLOBAL, p_{n});')
    policy = plan['policy']
    if policy == 'block':
        emit(f'for (int task=(rank*{t}+{r-1})/{r}; task<((rank+1)*{t}+{r-1})/{r}; ++task) {{')
    else:
        bound = max(map(len, plan['owners']))
        emit(f'for (int i=0;i<{bound};++i) {{')
    if plan['pipeline']:
        emit('ppl::enable_pipeline();')
    if policy != 'block':
        formula = f'i*{r}+rank' if policy == 'cycle' else f'((i/2)*{r}+rank)*2+(i%2)'
        emit(f'int task={formula};')
        if bound*r != t:
            emit(f'if (task>={t}) continue;')

    def local(name, rows, cols, dtype="float"):
        emit(f'dim4 s_{name}={{1,{rows},1,{cols}}};')
        if name == 'coef' and plan.get('score_slots', 1) > 1:
            emit('dim4 pool={' + str(plan['score_slots']) + ',64,1,64};')
            emit('auto coef=make_tensor<float>(pool,s_coef);')
        else:
            emit(f'auto {name}=make_tensor<{dtype}>(s_{name},s_{name});')
    for n, rows, w in zip(names[:-1], (64,64,1,1,64,64,1), (64,64,64,64,128,128,1)):
        u = f'(task/{plan["shape"][2]})' if plan['compact'] and n in ('cb','C') else 'task'
        local(n, rows, w, 'fp16')
        emit(f'dim4 at_{n}={{0,{u}*{rows},0,0}};')
        emit(f'dma::load({n},g_{n}.sub_view(s_{n},at_{n}));')
    for z in ('x','cb','dt','dA_cumsum','D'):
        local('f_'+z, 64 if z in ('x','cb') else 1, 1 if z == 'D' else 64)
        emit(f'tiu::cast(f_{z},{z},RM_HALF_TO_EVEN);')
    # The row and column are two compact views of the same global data.
    # A separate read avoids a local transpose into an incompatible layout.
    local('halfcol',64,1,'fp16')
    local('col',64,1)
    emit(f'dim4 vg={{1,{t*64},1,1}}; auto column=gtensor<fp16>(vg,GLOBAL,p_dA_cumsum);')
    emit('dim4 adr={0,64*task,0,0}; dma::load(halfcol,column.sub_view(s_halfcol,adr));')
    emit('tiu::cast(col,halfcol,RM_HALF_TO_EVEN);')
    local('decay',64,1)
    emit('fexp(decay,col,&s_col,&s_col);')
    for name in ['history','state','delta','ex','scores','coef','scan','residual','sum','output']:
        local(name,64,64)
    emit('tiu::fmm2(history,C,prev_states,false,true,false,false,false,DT_FP32);')
    emit('tiu::fmul(state,history,decay);')
    emit('tiu::fsub(delta,col,f_dA_cumsum);')
    emit('fexp(ex,delta,&s_delta,&s_delta);')
    emit('tiu::fmul(scores,ex,f_cb);')
    emit('tiu::fmul(coef,scores,f_dt);')
    # Mask scores before multiplication. Diagonal belongs to the causal domain.
    emit('for (int row=0;row<63;++row) {')
    emit('dim4 upper={1,1,1,63-row}; dim4 off={0,row,0,row+1};')
    emit('auto masked=coef.sub_view(upper,off); tiu::fill(masked,0.0f); }')
    if "issues" in plan.get("reduction", {}):
        schedule = plan["reduction"]
        emit("tiu::fill(scan,0.0f);")
        for action, i in schedule["issues"]:
            start = schedule["parts"][i]["start"]
            if action == "prepare":
                local(f"left{i}", 64, 16, "fp16")
                local(f"right{i}", 16, 64, "fp16")
                emit(f"dim4 src{i}={{0,0,0,{start}}};")
                emit(f"dim4 off_x{i}={{0,task*64+{start},0,0}};")
                emit(f"auto scores{i}=coef.sub_view(s_left{i},src{i});")
                emit(f"tiu::cast(left{i},scores{i},RM_HALF_TO_EVEN);")
                emit(f"dma::load(right{i},g_x.sub_view(s_right{i},off_x{i}));")
            else:
                local(f"partial{i}", 64, 64)
                emit(f"tiu::fmm2(partial{i},left{i},right{i},false,false,false,false,false,DT_FP32);")
                emit(f"tiu::fadd(scan,scan,partial{i});")
    elif 'reduction' in plan:
        schedule = plan['reduction']
        emit('tiu::fill(scan,0.0f);')
        emit(f'for(int k=0;k<{len(schedule["parts"])};++k) {{')
        if schedule['pipeline']:
            emit('ppl::enable_pipeline();')
        local('l',64,16,'fp16')
        local('rhs',16,64,'fp16')
        local('partial',64,64)
        emit('dim4 src={0,0,0,k*16}; dim4 off_x={0,task*64+k*16,0,0};')
        emit('auto scores_k=coef.sub_view(s_l,src);')
        emit('tiu::cast(l,scores_k,RM_HALF_TO_EVEN);')
        emit('dma::load(rhs,g_x.sub_view(s_rhs,off_x));')
        emit('tiu::fmm2(partial,l,rhs,false,false,false,false,false,DT_FP32);')
        emit('tiu::fadd(scan,scan,partial);')
        emit('}')
    elif plan["step"] == 64:
        local("lhs", 64, 64, "fp16")
        emit("tiu::cast(lhs,coef,RM_HALF_TO_EVEN);")
        emit("tiu::fmm2(scan,lhs,x,false,false,false,false,false,DT_FP32);")
    else:
        # A sliced local view can encode the column offset or lane offset
        # in the matrix operand. Form compact tensors before issuing NN.
        # The additional global x reads are part of the kernel.
        for pair in plan["operands"]:
            k, end = pair["coeff_columns"]
            emit("{")
            local("l", 64, end-k, "fp16")
            local("rhs", end-k, 64, "fp16")
            emit(f"dim4 src={{0,0,0,{k}}};")
            emit(f"dim4 off_x={{0,task*64+{pair['x_rows'][0]},0,0}};")
            emit("auto scores_k=coef.sub_view(s_l,src);")
            emit("tiu::cast(l,scores_k,RM_HALF_TO_EVEN);")
            emit("dma::load(rhs,g_x.sub_view(s_rhs,off_x));")
            update = "true" if pair["version"] else "false"
            emit(f"tiu::fmm2(scan,l,rhs,false,false,false,false,{update},DT_FP32);")
            emit("}")
    emit('tiu::fmul(residual,f_x,f_D);')
    emit('tiu::fadd(sum,state,scan);')
    emit('tiu::fadd(output,sum,residual);')
    local('result',64,64,'fp16')
    emit('tiu::cast(result,output,RM_HALF_TO_EVEN);')
    emit('dim4 dest={0,1+64*task,0,0};')
    emit('dma::store(g_out.sub_view(s_result,dest),result);')
    return '\n'.join(lines + ['}', '}', ''])
