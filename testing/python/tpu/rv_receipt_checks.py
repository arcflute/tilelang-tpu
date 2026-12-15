# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Supplemental structural checks for the isolated serial observation profile.

Call after the frame, ABI and source audits. A matching receipt confers no rights.
"""
import re


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(x, lo, hi):
    return type(x) is int and lo <= x <= hi


def check_serial_capture(row, ticket):
    process = row["process"]
    terminal = row["terminal"]
    limits = row["limits"]
    require(limits["memory.max"] == "6442450944" and limits["memory.swap.max"] == "0"
            and limits["pids.max"] == "128" and limits["cpu.max"] is None
            and process["cpu_hard"] is False, "service limits")
    require(row["masks"] == sorted("/proc/" + name for name in
            "acpi asound bus fs irq kcore keys scsi sys sysrq-trigger timer_list".split())
            and {"rw", "nodev", "nosuid", "noexec"} <= set(row["proc"])
            and "ro" not in row["proc"], "private procfs")
    cpus = process["cpu_set"]
    require(1 <= len(cpus) <= 2 and sorted(set(cpus)) == cpus and
            all(integer(c, 0, 2**31-1) for c in cpus), "CPU affinity")
    require(process["samples"] and len(process["samples"]) == len(process["task_masks"]),
            "missing samples")
    for sample, masks in zip(process["samples"], process["task_masks"]):
        require(masks and all(m and all(type(c) is int and c in cpus for c in m) for m in masks)
                and integer(sample["memory"], 1, int(limits["memory.max"]))
                and integer(sample["shmem"], 0, 512*1024*1024-1)
                and integer(sample["tasks"], 1, 128), "tree sample")
    require(integer(process["wall"], 60, 60) and integer(process["stop"], 5, 5)
            and integer(process["exited"], 3, 3) and process["namespace_init_pidfd"] is True
            and terminal["inactive"] is terminal["complete"] is terminal["tree_empty"] is True
            and terminal["service"] == "success" and integer(terminal["status"], 0, 0)
            and terminal["numeric_match"] is True, "exit")
    require(ticket["strict"] == row["stderr_strict"] == "CLEAR" and row["status"] == "STRICT"
            and ticket["tree_empty"] is ticket["returned"] is row["launch_permit"] is True
            and integer(row["logical"], 1, 1) and integer(row["prepared"], 31, 31), "gate")
    require(set(row["ingress"]) == {"stdout", "stderr"}, "capture channels")
    for channel, capture in row["ingress"].items():
        require(capture["io_ok"] is capture["eof"] is True and capture["truncated"] is False
                and all(integer(i, 1, 16384) for i in capture["chunks"])
                and integer(capture["count"], 1, 262144)
                and sum(capture["chunks"]) == capture["count"]
                and capture["digest"] == ticket["raw"+channel], "capture")
    require(type(row["cut"]) is type(terminal["stderr_bytes"]) is int
            and type(row["fence_bytes"]) is type(row["ingress"]["stderr"]["diagnostics"]) is int,
            "capture types")
    require(row["stderr_full"] == ticket["rawstderr"] and
            row["cut"] == terminal["stderr_bytes"] == row["ingress"]["stderr"]["count"]
            and row["ingress"]["stderr"]["diagnostics"] == 13 and row["fence_bytes"] == 56,
            "launch cut")
    for call in row["calls"]:
        if call["phase"] != "params":
            require(type(call["index"]) is int, "call ordinal")


def check_chain(records, closed, *, modules):
    require(closed["sealed"] is True and len(records) == len(closed["entries"]) == 3, "chain")
    require(len({row["module"] for row in records}) == len(records), "reused module")
    prior, seen = {}, set()
    for idx, (row, item) in enumerate(zip(records, closed["entries"])):
        require(item["previous"] == prior and integer(item["index"], idx, idx) and
                item["scope"] == row["id"] and row["module"] == item["module"] == modules[row["name"]] and
                row["name"] == item["name"] == ("S_ref", "S_layout", "S_order")[idx], "identity")
        for key in ("claim", "launch", "release", "scope", "receipt"):
            value = item[key]
            require(re.fullmatch("[0-9a-f]{64}", value) and value not in seen, "reused receipt")
            seen.add(value)
        check_serial_capture(row, item)
        prior[row["name"]] = item["receipt"]


def registration(doc, witness, *, constructor_digest):
    """Fixed x86-64 SysV subset. The separate instruction trace checks call parameters."""
    target = doc["startup"]
    # The expected digest comes from the separately frozen object profile.
    require(re.fullmatch("[0-9a-f]{64}", constructor_digest)
            and witness["code_sha"] == constructor_digest
            and type(witness["size"]) is int
            and all(type(row[i]) is int for row in witness["init"] + witness["rel"]
                    for i in (0, 1, 3)), "constructor bytes and relocation types")
    require(witness["object"] == doc["object"] and target == "main_kernel_wrapper"
            and witness["fn"] == "tpu_kernel_register_main_kernel"
            and witness["init"] == [[0, 1, witness["fn"], 0]] and witness["size"] == 25
            and witness["entry"] == "main_kernel" and witness["rel"] == [
                [7, 42, target, -4], [16, 2, ".LC2", -4], [21, 4, "tpu_register_kernel_func", -4]],
            "constructor binding")
    require([i[1:] for i in doc["code"][target]] ==
            [[4, "endbr64", "", None], [5, "jmp", "", "main_kernel"]], "wrapper")
    require([i[2:] for i in doc["code"]["fw_log"]] ==
            [["endbr64", "", None], ["ret", "", None]], "extra logging behavior")
    for name in ("main_kernel", "example"):
        stack, depth, returned, fail = [], 0, False, None
        for pc, length, op, args, symbol in doc["code"][name]:
            if returned:
                require(pc == fail and op == "call" and symbol == "__stack_chk_fail", "unreachable")
                fail = None
                continue
            if op == "push" and depth:
                # Arguments passed on the stack after reserving the frame.
                depth += 8
            elif op == "pop" and depth:
                require(depth >= 8, "argument cleanup")
                depth -= 8
            elif op == "push":
                require(args in ("rbx","rbp","r12","r13","r14","r15") and args not in stack,
                        "callee save")
                stack.append(args)
            elif op == "pop":
                require(depth == 0 and stack and args == stack.pop(), "callee restore")
            elif op in ("sub", "add") and args.startswith("rsp,"):
                depth += (1 if op == "sub" else -1)*int(args.split(",")[1], 0)
                require(depth >= 0, "stack balance")
            elif op == "jne":
                require(name == "example" and fail is None, "control flow")
                fail = int(args.split()[0], 16)
            elif op == "ret":
                require(not stack and not depth and not args, "return state")
                returned = True
            elif op.startswith("j"):
                raise ValueError("unverified branch")
        require(returned and fail is None, "missing return or failure edge")
