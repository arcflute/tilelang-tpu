# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Explain the actual RV lowering; does not transform IR or emit instructions."""
import re
from collections import Counter
from tvm import tir, arith, ir
from .taskgraph import Access, Task, diagnose, verify_graph


def _name(call):
    if isinstance(call, tir.Call) and getattr(call.op, "name", None) == "tir.call_extern":
        return str(call.args[0].value)
    return None


def _calls(func):
    result = []
    tir.stmt_functor.post_order_visit(func.body, lambda n: result.append(n) if _name(n) else None)
    return result


def explain(before, after, events, original=None):
    """Join semantic calls, native allocation and observed C++ emission once.

    Static loops are expanded only within a small analysis budget. Unknown
    control flow is explicitly conservative. IDs identify both the static IR
    origin and the finite iteration instance; no dependence distance is shifted.
    """
    records = [{str(k): str(v) for k, v in e.items()} for e in events]
    emitted = {e["task_id"]: e for e in records if e["kind"] == "operation"}
    allocs = {e["buffer"]: e for e in records if e["kind"] == "allocation"}
    allocation_counts = Counter(e["buffer"] for e in records if e["kind"] == "allocation")
    tasks, notes = [], []
    for gv, func in after.functions.items():
        fname = str(func.attrs["global_symbol"])
        old = before[gv]
        calls, old_calls = _calls(func), _calls(old)
        if len(calls) != len(old_calls) or any(not ir.structural_equal(a, b) for a, b in zip(calls, old_calls)):
            raise ValueError("semantic call identity changed across address assignment")
        call_ids = {c: f"{fname}/t{i}" for i, c in enumerate(calls)}
        if set(call_ids.values()) != {k for k in emitted if k.startswith(fname + "/")}:
            raise ValueError("IR/emission identity mismatch; refusing a guessed configuration trace")
        buffers = {}
        for b in func.buffer_map.values():
            buffers[b.data] = f"{fname}/buffer{len(buffers)}:{b.data.name}"
        def register(node):
            if isinstance(node, tir.Allocate) and node.buffer_var not in buffers:
                buffers[node.buffer_var] = f"{fname}/buffer{len(buffers)}:{node.buffer_var.name}"
        tir.stmt_functor.post_order_visit(func.body, register)
        # Views with different shape/stride/offset cannot share rectangular
        # coordinates merely because they share one data Var.
        layouts = {}
        def register_layout(node):
            if isinstance(node, tir.BufferLoad):
                b = node.buffer
                signature = (str(b.dtype), tuple(str(x) for x in b.shape),
                             tuple(str(x) for x in b.strides), str(b.elem_offset))
                layouts.setdefault(b.data, set()).add(signature)
        tir.stmt_functor.post_order_visit(func.body, register_layout)
        noalias = bool(func.attrs.get("tir.noalias", False))
        analyzer = arith.Analyzer()
        def integer(expr, bindings):
            value = analyzer.simplify(tir.stmt_functor.substitute(expr, bindings))
            return int(value.value) if isinstance(value, tir.IntImm) else None
        def access(expr, bindings):
            if not isinstance(expr, tir.Call) or getattr(expr.op, "name", None) != "tl.region":
                raise ValueError("unsupported semantic tensor operand")
            load = expr.args[0]
            if not isinstance(load, tir.BufferLoad):
                raise ValueError("region does not retain a logical BufferLoad")
            b = load.buffer
            if b.data not in buffers:
                buffers[b.data] = f"{fname}/buffer{len(buffers)}:{b.data.name}"
            local = b.scope() in ("shared", "shared.dyn", "local", "local.fragment")
            bounds = []
            for index, extent in zip(load.indices, expr.args[2:]):
                lo, size = integer(index, bindings), integer(extent, bindings)
                if lo is None or size is None or size <= 0:
                    bounds = None
                    break
                bounds.append((lo, lo + size))
            if (len(load.indices) != len(expr.args) - 2 or b.strides or
                    integer(b.elem_offset, bindings) != 0 or len(layouts.get(b.data, ())) != 1):
                bounds = None
            native = None
            key = b.data.name
            if local and key in allocs and allocation_counts[key] == 1:
                a = allocs[key]
                native = {k: int(a[k]) for k in ("address", "bytes_per_lane", "lanes", "alignment", "bank_bytes", "bank_count")}
                native.update(layout=a["layout"], allocation=buffers[b.data],
                              envelope="all_lanes_conservative", version="original_unversioned",
                              logical_shape=[str(x) for x in b.shape], dtype=str(b.dtype),
                              padding="included_in_native_per_lane_envelope",
                              lifetime="original_IR_allocation_scope; no early reuse proof",
                              source="observed native allocator attribute + codegen native size helper")
                native["banks_touched_per_lane_envelope"] = list(range(native["address"] // native["bank_bytes"],
                    (native["address"] + native["bytes_per_lane"] - 1) // native["bank_bytes"] + 1))
            space = "LMEM" if local else "GMEM" if b.scope() == "global" else "UNKNOWN"
            return Access(buffers[b.data], int(expr.args[1].value), space,
                          tuple(bounds) if bounds is not None else None, not local and not noalias, native)
        def walk(stmt, bindings, iterations, uncertainty):
            if len(tasks) >= 128:
                raise ValueError("finite analysis budget exceeded")
            if isinstance(stmt, tir.SeqStmt):
                for part in stmt.seq:
                    walk(part, bindings, iterations, uncertainty)
            elif isinstance(stmt, tir.For):
                # Stable loop identity depends on the IR node, not expansion order.
                loop = loop_ids[stmt.loop_var]
                lo, size = integer(stmt.min, bindings), integer(stmt.extent, bindings)
                if lo is None or size is None or not 0 <= size <= 8:
                    notes.append("unexpanded loop: " + loop)
                    walk(stmt.body, bindings, iterations, uncertainty + ("unknown_or_large_loop_relation",))
                else:
                    for ordinal in range(size):
                        env = dict(bindings);env[stmt.loop_var] = tir.IntImm(stmt.loop_var.dtype, lo + ordinal)
                        walk(stmt.body, env, iterations + ((loop, ordinal),), uncertainty)
            elif isinstance(stmt, tir.IfThenElse):
                condition = integer(stmt.condition, bindings)
                if condition is not None:
                    branch = stmt.then_case if condition else stmt.else_case
                    if branch is not None:
                        walk(branch, bindings, iterations, uncertainty)
                else:
                    for branch in (stmt.then_case, stmt.else_case):
                        if branch is not None:
                            walk(branch, bindings, iterations, uncertainty + ("conditional_control_unknown",))
            elif isinstance(stmt, tir.Evaluate) and _name(stmt.value):
                call = stmt.value; origin = call_ids[call]; operation = _name(call)
                emission = emitted[origin]; c = emission["emitted_c"]
                if emission["operation"] != operation:
                    raise ValueError("IR/emission operation identity mismatch")
                unknown = list(uncertainty)
                operands, resource = [], "unknown"
                if operation in ("tl.tpu.copy", "tl.tpu.add"):
                    for operand in call.args[1:]:
                        operands.append(access(operand, bindings))
                    if any(str(a.args[0].buffer.dtype) != "float16" for a in call.args[1:]):
                        unknown.append("dtype_outside_M1_FP16_scope")
                    resource = "tensor_dma" if operation.endswith("copy") else "tensor_arithmetic"
                    if any(a.space == "UNKNOWN" for a in operands):
                        unknown.append("unsupported_address_space")
                    if any(a.region is None for a in operands):
                        unknown.append("dynamic_or_unknown_region")
                    if any(a.space == "LMEM" and a.native is None for a in operands):
                        unknown.append("native_allocation_unknown")
                else:
                    unknown.append("unsupported_operation_or_implicit_scratch")
                # These are actual emitted calls captured at codegen, not a
                # high-level opcode -> register-number lookup table.
                regs = set(re.findall(r"\brvt_(tr|gr|cr)\(\s*(\d+)\s*,", c))
                state_names = {kind.upper() + number for kind, number in regs}
                state_names.update("CFG:" + key for key in re.findall(r"\brvt_cfg_([a-zA-Z0-9_]+)\(", c))
                descriptors = [e for e in records if e["kind"] == "descriptor" and e["task_id"] == origin]
                if not {e["register"] for e in descriptors}.issubset(state_names):
                    raise ValueError("descriptor side channel differs from actual emitted fragment")
                states = tuple(Access("state:" + s, 3, "configuration") for s in sorted(state_names))
                if not states and operation in ("tl.tpu.copy", "tl.tpu.add"):
                    unknown.append("missing_late_configuration_evidence")
                completion = None
                if "rvt_sync" in c or operation.startswith("rvt_sync"):
                    completion = {"scope": "UNKNOWN", "proven": False,
                                  "evidence": "emitted sync request; SDK blocking/visibility contract not supplied"}
                instance = origin + ("@" + ",".join(f"{k}={v}" for k, v in iterations) if iterations else "")
                tasks.append(Task(instance, origin, operation, tuple(operands), states,
                                  iterations, tuple(sorted(set(unknown))), completion,
                                  {"before_address_ir": str(old_calls[calls.index(call)]),
                                   "after_address_ir": str(call), "span": str(call.span),
                                   "emitted_c": c, "descriptors": descriptors,
                                   "sdk_internal_effects": "UNKNOWN", "configuration_capture": "UNKNOWN",
                                   "implicit_scratch": "none_emitted_for_supported_Copy_Add; SDK internals UNKNOWN"}, resource))
            elif isinstance(stmt, tir.BlockRealize):
                walk(stmt.block, bindings, iterations, uncertainty)
            elif isinstance(stmt, tir.Block):
                if stmt.init is not None:
                    walk(stmt.init, bindings, iterations, uncertainty)
                walk(stmt.body, bindings, iterations, uncertainty)
            elif hasattr(stmt, "body"):
                env = dict(bindings)
                if isinstance(stmt, tir.LetStmt):
                    env[stmt.var] = tir.stmt_functor.substitute(stmt.value, bindings)
                extra = ("unsupported_control_or_effect",) if isinstance(stmt, tir.While) else ()
                walk(stmt.body, env, iterations, uncertainty + extra)
            else:
                # Unknown statements are barriers to inference, not absent work.
                note = "unhandled statement: " + type(stmt).__name__
                notes.append(note)
                origin = f"{fname}/unknown{len(tasks)}"
                tasks.append(Task(origin, origin, type(stmt).__name__, iteration=iterations,
                                  unknown=(note,), source={"ir": str(stmt)}))
        loop_ids = {}
        def register_loop(node):
            if isinstance(node, tir.For):
                loop_ids[node.loop_var] = f"loop{len(loop_ids)}:{node.loop_var.name}"
        tir.stmt_functor.post_order_visit(func.body, register_loop)
        walk(func.body, {}, (), ())
    graph = diagnose(tasks)
    errors = verify_graph(tasks, graph)
    if errors:
        raise ValueError("; ".join(errors))
    graph.update(status="partial_explanation", diagnostics=sorted(set(notes)), emission_events=records,
                 global_obligations=[{"domain": "SDK_internal_effects", "applies_to": "all_tasks",
                                      "status": "UNKNOWN", "meaning": "missing edges do not establish reorderability"}],
                 resource_basis="observed RV instruction class, not independent physical engines",
                 limits=["finite static instances only; no universal loop proof", "SDK internal effects, configuration capture and memory visibility UNKNOWN",
                         "native per-lane envelopes are conservative; no bank contention model", "no scheduling, synchronization removal, versioning or cost inference"],
                 stages={"input": original.script() if original is not None else "UNKNOWN: input stage not supplied",
                         "before_address": before.script(), "after_address": after.script()})
    counts = Counter(e["domain"] for e in graph["edges"])
    satisfied = sum(e["status"] == "satisfied_by_original_completion" for e in graph["edges"])
    graph["summary"] += (f"\nLogical data constraints: {counts['logical']}; native address constraints: {counts['physical']}; "
                         f"configuration constraints: {counts['configuration']}."
                         f"\nSatisfied by an original scoped completion contract: {satisfied}. "
                         "Other constraints restrict reordering; they do not diagnose the existing program as incorrect."
                         "\nSDK internal effects/capture/visibility remain unknown; no concurrency or performance conclusion.")
    return graph


def explain_safely(before, after, events, original=None):
    try:
        return explain(before, after, events, original)
    except Exception as exc:
        return {"schema_version": 1, "mode": "explain", "status": "analysis_failed",
                "reordering_enabled": False, "program_legality": "not_adjudicated",
                "physical_concurrency": "UNKNOWN", "tasks": [], "edges": [],
                "diagnostics": [f"{type(exc).__name__}: {exc}"],
                "summary": "Analysis unavailable; original code generation preserved. No independence conclusion."}
