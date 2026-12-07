# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Finite compiler-only object/value/plan descriptions, not a scheduler.

This builder uses pairwise region reasoning for a certificate proposal. The
independent verifier instead reconstructs reads/definitions with a cell history
and runs an asynchronous event machine; it never calls this builder/diagnose.
"""
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from .taskgraph import Access, logical_relation, hazards
from .rv_contracts import digest


def program_from_tasks(tasks, scope, *, obligations=(), final_wait=False):
    rows = [asdict(t) if is_dataclass(t) else deepcopy(t) for t in tasks]
    objects, values, definitions = {}, [], {}
    for t in rows:
        for i, a in enumerate(t["accesses"]):
            storage = a["storage"]
            native = a.get("native")
            obj = {"id": storage, "space": a["space"], "initial": a["space"] == "GMEM",
                   "native": deepcopy(native),
                   "lexical_scope": native.get("lexical_scope") if native else "external",
                   "allocation_instance": native.get("allocation", storage) if native else storage}
            if storage in objects and objects[storage] != obj:
                raise ValueError("conflicting allocation/object identity: " + storage)
            objects[storage] = obj
        # All reads refer to values before this operation, including in-place
        # arithmetic whose output operand appears first in RV call syntax.
        for i, a in enumerate(t["accesses"]):
            if a["mode"] & 1:
                for value in definitions.get(a["storage"], []):
                    value["consumers"].append({"task": t["name"], "access": i})
        for i, a in enumerate(t["accesses"]):
            if a["mode"] & 2:
                value = {"id": t["name"] + "/w" + str(i), "object": a["storage"],
                         "definition": t["name"], "region": a["region"], "consumers": [],
                         "meaning": "conservative candidate definitions; verifier checks exact finite cells independently"}
                values.append(value)
                definitions.setdefault(a["storage"], []).append(value)
    return {"schema": 1, "scope": deepcopy(scope), "tasks": rows, "objects": objects,
            "logical_values": values, "obligations": list(obligations),
            "final_wait_observed": final_wait,
            "lifetime_model": "lexical object != in-flight reservation; release requires independent completion facts"}


def proposed_dependencies(program):
    """An untrusted proposal, deliberately separate from the event checker."""
    result = []
    rows = program["tasks"]
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            delta = [[k, dict(b["iteration"])[k] - v] for k, v in a["iteration"] if k in dict(b["iteration"])]
            for x in a["accesses"]:
                for y in b["accesses"]:
                    relation = logical_relation(Access(**x), Access(**y))
                    if relation == "proven_disjoint":
                        continue
                    for kind in hazards(x["mode"], y["mode"]):
                        row = {"source": a["name"], "destination": b["name"], "kind": kind,
                               "storage": x["storage"], "distance": delta,
                               "certainty": "exact" if (x["storage"] == y["storage"] and relation == "overlap"
                                   and all(t.get("source", {}).get("execution_condition", "finite_unconditional") == "finite_unconditional" for t in (a, b))) else "possible"}
                        if row not in result:
                            result.append(row)
            group = a.get("source", {}).get("numerical_order_group")
            if group and group == b.get("source", {}).get("numerical_order_group"):
                result.append({"source": a["name"], "destination": b["name"], "kind": "numerical_order",
                               "storage": group, "distance": delta, "certainty": "exact"})
    return result


def original_plan(program, *, wait_each=False):
    """Explicit offline plan; wait_each adds hypothetical TEST waits, not IR."""
    allocations = {key + "/v0": {"object": key, "version": 0, "space": obj["space"],
                                   "native": deepcopy(obj["native"])} for key, obj in program["objects"].items()}
    events = []
    for t in program["tasks"]:
        if any(s["mode"] & 2 for s in t["states"]):
            events.append({"kind": "configure", "task": t["name"]})
        events.append({"kind": "issue", "task": t["name"]})
        if wait_each:
            events.append({"kind": "wait", "rule": "all", "covers": [t["name"]], "source": "hypothetical offline plan"})
    if program["final_wait_observed"] or wait_each:
        events.append({"kind": "wait", "rule": "all", "covers": [t["name"] for t in program["tasks"]],
                       "source": "observed wrapper request" if program["final_wait_observed"] else "hypothetical offline plan"})
    return {"schema": 1, "compiler_only": True, "applied_to_IR": False,
            "program_digest": digest(program),
            "task_sources": {t["name"]: digest(t) for t in program["tasks"]},
            "allocations": allocations,
            "bindings": {t["name"]: [a["storage"] + "/v0" for a in t["accesses"]] for t in program["tasks"]},
            "dependencies": proposed_dependencies(program), "events": events,
            "final_consumers": ["host"]}
