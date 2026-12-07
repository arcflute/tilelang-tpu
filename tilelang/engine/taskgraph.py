# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Small backend-independent effects graph, without scheduling or cost imports.

Access/Task/Edge and the RAW/WAR/WAW closure adapt the existing MIT TileLang
workload scheduler vocabulary. Regions, alias uncertainty, and completion
obligations are explicit here; its phase planner/version allocator is not used.
"""
from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Access:
    storage: str
    mode: int  # read=1, write=2, read/write=3
    space: str = "LMEM"
    region: Optional[tuple] = None  # rectangular half-open coordinates, not flat bytes
    may_alias: bool = False
    native: Optional[dict] = None  # native per-lane envelope, NOT logical size


@dataclass(frozen=True)
class Task:
    name: str
    origin: str
    operation: str
    accesses: tuple = ()
    states: tuple = ()
    iteration: tuple = ()  # (loop-id, actual iteration ordinal), outer to inner
    unknown: tuple = ()
    completion: Optional[dict] = None
    source: dict = field(default_factory=dict)
    resource: str = "unknown"  # instruction class only, never a physical engine


@dataclass(frozen=True)
class Edge:
    source: str
    destination: str
    distance: tuple
    kind: str
    domain: str
    storage: str
    relation: str
    status: str = "requires_order_or_completion"
    evidence: str = "effects"


def region_relation(a, b):
    if a is None or b is None or len(a) != len(b):
        return "possible_overlap"
    if any(x[1] <= y[0] or y[1] <= x[0] for x, y in zip(a, b)):
        return "proven_disjoint"
    return "overlap"


def logical_relation(a, b):
    if "UNKNOWN" in (a.space, b.space):
        return "possible_alias"
    if a.space != b.space:
        return "proven_disjoint"
    if a.storage == b.storage:
        return region_relation(a.region, b.region)
    if a.may_alias or b.may_alias:
        return "possible_alias"
    return "proven_disjoint"


def native_metadata(native):
    """Validate nonempty per-lane allocation envelopes before arithmetic.

    A zero-trip task has no instances; it must not be represented by a zero or
    negative nonempty allocation. Missing facts are UNKNOWN, malformed facts
    are INVALID. Geometry here is a compiler model, not a measured capacity.
    """
    if native is None:
        return [], ["native_metadata_missing"]
    if not isinstance(native, dict):
        return ["native_metadata_not_mapping"], []
    errors, unknown = [], []
    positive = ("bytes_per_lane", "lanes", "alignment", "bank_bytes", "bank_count", "capacity_per_lane")
    for key in ("address",) + positive:
        if key not in native or native[key] is None:
            if key in ("address", "bytes_per_lane", "lanes", "alignment"):
                unknown.append("native_missing:" + key)
            continue
        value = native[key]
        if type(value) is not int or value < (0 if key == "address" else 1):
            errors.append("native_invalid:" + key)
    layout = native.get("layout")
    if layout is None:
        unknown.append("native_missing:layout")
    elif not isinstance(layout, str) or not layout:
        errors.append("native_invalid:layout")
    elif layout not in ("per_lane", "native_shape4_hw_aligned_per_lane"):
        unknown.append("native_layout_not_supported")
    if not errors:
        address, size, alignment = (native.get(k) for k in ("address", "bytes_per_lane", "alignment"))
        if alignment is not None and alignment & (alignment - 1):
            errors.append("native_alignment_not_power_of_two")
        if address is not None and alignment is not None and address % alignment:
            errors.append("native_misaligned_address")
        if size is not None and alignment is not None and size % alignment:
            errors.append("native_unpadded_envelope")
        capacity = native.get("capacity_per_lane")
        if native.get("bank_bytes") is not None and native.get("bank_count") is not None:
            bank_capacity = native["bank_bytes"] * native["bank_count"]
            if capacity is not None and capacity > bank_capacity:
                errors.append("native_capacity_exceeds_bank_geometry")
            capacity = bank_capacity if capacity is None else min(capacity, bank_capacity)
        if capacity is None:
            unknown.append("native_capacity_unknown")
        elif address is not None and size is not None and address + size > capacity:
            errors.append("native_capacity_exceeded")
    return errors, unknown


def physical_relation(a, b):
    if a.space != "LMEM" or b.space != "LMEM":
        return "not_applicable"
    x, y = a.native, b.native
    ex, ux = native_metadata(x)
    ey, uy = native_metadata(y)
    if ex or ey:
        return "invalid_native_metadata"
    if ux or uy:
        return "unknown_native_layout"
    if (x.get("layout"), x.get("lanes")) != (y.get("layout"), y.get("lanes")):
        return "unknown_native_layout"
    for key in ("bank_bytes", "bank_count"):
        if x.get(key) is not None and y.get(key) is not None and x[key] != y[key]:
            return "unknown_native_layout"
    # Both envelopes cover every lane conservatively. A disjoint envelope in
    # EACH lane proves disjointness; overlap does not prove bank contention.
    if x["address"] + x["bytes_per_lane"] <= y["address"] or y["address"] + y["bytes_per_lane"] <= x["address"]:
        return "proven_disjoint"
    return "possible_per_lane_overlap"


def hazards(a, b):
    return [k for k, yes in (("RAW", a & 2 and b & 1),
                             ("WAR", a & 1 and b & 2),
                             ("WAW", a & 2 and b & 2)) if yes]


def distance(a, b):
    x, y = dict(a.iteration), dict(b.iteration)
    return tuple((k, y[k] - x[k]) for k in x if k in y)


def diagnose(tasks):
    """Finite original-order instances. No scheduling/legal-program verdict.

    No caller-filled completion flag discharges a semantic effect.
    This report is not the independent M2 plan admission check.
    """
    if len(tasks) > 128:
        raise ValueError("analysis budget: at most 128 finite task instances")
    edges = set()
    for i, a in enumerate(tasks):
        for j in range(i + 1, len(tasks)):
            b = tasks[j]
            # An explanation annotation is not an admitted completion contract.
            # Semantics (including UNKNOWN effects) survive all waits. M2's
            # independent event checker handles scoped release/visibility.
            status = "requires_order_or_completion"
            def add(kind, domain, storage, relation):
                edges.add(Edge(a.name, b.name, distance(a, b), kind, domain,
                               storage, relation, status))
            for x in a.accesses:
                for y in b.accesses:
                    hs = hazards(x.mode, y.mode)
                    if not hs:
                        continue
                    relation = logical_relation(x, y)
                    if relation != "proven_disjoint":
                        for kind in hs:
                            add(kind, "logical", x.storage + ":" + y.storage, relation)
                    physical = physical_relation(x, y)
                    if physical not in ("not_applicable", "proven_disjoint"):
                        for kind in hs:
                            add(kind, "physical", x.storage + ":" + y.storage, physical)
            for x in a.states:
                for y in b.states:
                    if x.storage == y.storage:
                        for kind in hazards(x.mode, y.mode):
                            add(kind, "configuration", x.storage, "same_state_capture_unknown")
            if a.unknown or b.unknown:
                add("UNKNOWN", "effects", "*", "cannot_prove_independence")
            if a.resource == b.resource == "tensor_arithmetic":
                add("numerical_order", "semantic", "", "preserve_original_order")
    result = sorted(edges, key=lambda e: (e.source, e.destination, e.domain, e.kind, e.storage))
    return {"schema_version": 1, "mode": "explain", "tasks": [asdict(t) for t in tasks],
            "edges": [asdict(e) for e in result], "program_legality": "not_adjudicated",
            "reordering_enabled": False, "physical_concurrency": "UNKNOWN",
            "summary": f"{len(tasks)} tasks; {len(result)} ordering/completion constraints; no reordering performed"}


def verify_graph(tasks, graph):
    """Check representation plus reconstruct the required closure.

    Semantic distances are immutable: no version plan exists in this batch.
    This validates the explanation, not device executability.
    """
    errors = []
    ids = [t.name for t in tasks]
    if len(set(ids)) != len(ids):
        errors.append("duplicate task identity")
    for t in tasks:
        for a in t.accesses + t.states:
            if a.native is not None:
                errors.extend(native_metadata(a.native)[0])
            if a.mode not in (1, 2, 3):
                errors.append("invalid access mode")
            if a.region is not None and any(len(x) != 2 or x[0] < 0 or x[1] <= x[0] for x in a.region):
                errors.append("invalid region")
        if {a.storage for a in t.accesses} & {a.storage for a in t.states}:
            errors.append("configuration and tensor identity namespaces overlap")
    required = diagnose(tasks)["edges"]
    if graph.get("tasks") != [asdict(t) for t in tasks]:
        errors.append("task/effect identity mismatch")
    if graph.get("edges") != required:
        errors.append("missing or altered dependency/distance/completion evidence")
    return sorted(set(errors))
