# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent finite-plan checker, without code generation or runtime imports.

The producer proposes pairwise dependencies. This checker independently walks
finite logical cells in ORIGINAL order, then interprets candidate events with
separate completion/reuse/visibility/configuration reservations. It does not
call diagnose(), verify_graph(), or the plan producer's dependency routine.
A result is an immutable snapshot, not a hardware execution authorization.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
import json
from .rv_contracts import check_contract, digest, known, returned_configuration
from .taskgraph import Access, native_metadata, physical_relation, region_relation
from .rv_resources import bounds, union_bytes
from .rv_validation_boundary import validation_goal


@dataclass(frozen=True)
class ValidationResult:
    payload: str
    fingerprints: tuple

    def as_dict(self):
        return json.loads(self.payload)

    def is_current(self, program, plan, contract, context):
        try:
            return self.fingerprints == tuple(digest(x) for x in (program, plan, contract, context))
        except (ValueError, TypeError):
            return False


class _InputError(ValueError):
    pass


class _Checker:
    def __init__(self, program, plan, contract, context):
        self.p, self.q, self.c, self.ctx = program, plan, contract, context
        self.invalid, self.unknown, self.trace = [], [], []
        self.keys = set()
        self.tasks = {}
        self.original_order = False
        self.cells = {}
        self.expected = {}
        self.required = set()
        self.total_cells = 0
        self.config_definitions = {}
        self.renaming = []
        self.resources = {}
        self.metrics = {"peak_live_bytes_per_lane": 0, "peak_in_flight_tasks": 0, "wait_events": 0, "live_bytes_complete": True}
        self.value_flow = []
        self.goal = None
        self.handoff_outputs = []
        self.serial_completion_proved = False
        self.event_index = None

    def report(self, level, rule, tasks=(), storage=None, condition=None, detail=None):
        row = {"rule": rule, "tasks": list(tasks), "storage_or_state": storage,
               "required_condition": condition, "detail": detail,
               "origins": [{"task": n, "origin": self.tasks[n].get("origin"),
                            "iteration": self.tasks[n].get("iteration"),
                            "ir_source": self.tasks[n].get("source", {})}
                           for n in tasks if n in self.tasks]}
        if self.ctx.get('wait_change_domain'):
            row['event_index'] = self.event_index
        key = digest([level, rule, list(tasks), storage, condition, detail])
        if key not in self.keys:
            self.keys.add(key)
            (self.invalid if level == "INVALID" else self.unknown).append(row)

    def require(self, yes, rule):
        if not yes:
            raise _InputError(rule)

    def unconditional(self, name):
        return self.tasks[name]["source"].get("execution_condition", "finite_unconditional") == "finite_unconditional"

    def relation(self, a, b, aid, bid):
        """Local coordinates compare only for the SAME allocation/object.

        Different objects use native per-lane envelopes, never their unrelated
        tensor coordinates. An envelope overlap is conservative, not an exact
        bank/lane occupancy proof.
        """
        if aid == bid:
            return region_relation(a["region"], b["region"])
        if a["space"] == b["space"] == "LMEM":
            allocs = self.q["allocations"]
            x, y = dict(a, native=allocs[aid]["native"]), dict(b, native=allocs[bid]["native"])
            relation = physical_relation(Access(**x), Access(**y))
            if relation == "possible_per_lane_overlap":
                # Distinct loop allocation instances can retain the SAME native
                # coordinate mapping. This is not a flattened-envelope proof:
                # require the original TIR allocation identity and every layout
                # dimension, then compare logical coordinates in that mapping.
                nx, ny = x['native'], y['native']
                keys = ('input_lexical_scope','lexical_scope','address','lanes',
                        'layout','logical_shape','dtype','alignment','padding',
                        'bytes_per_lane','bank_bytes','bank_count')
                if (nx.get('input_lexical_scope') and
                        nx.get('input_scope_link_basis') == ny.get('input_scope_link_basis') == 'same_TIR_Var_identity' and
                        nx.get('layout') == 'native_shape4_hw_aligned_per_lane' and
                        all(nx.get(k) == ny.get(k) and nx.get(k) is not None for k in keys)):
                    return region_relation(a['region'], b['region'])
                # Exact, full envelope occupancy is permitted only as a test
                # assumption. Real allocator envelopes are NOT exact accesses.
                if (self.c["kind"] == "synthetic" and
                        all(z["native"].get("envelope") == "exact_full_all_lanes" for z in (x, y))):
                    return "overlap"
            return relation
        if a["space"] == "UNKNOWN" or b["space"] == "UNKNOWN":
            return "possible_alias"
        if a["space"] == b["space"] and (a["may_alias"] or b["may_alias"]):
            return "possible_alias"
        return "proven_disjoint"

    def region(self, a, name, index):
        r = a.get("region")
        if r is None:
            self.report("UNKNOWN", "dynamic_region", [name], a["storage"])
            return None
        self.require(isinstance(r, list) and 0 < len(r) <= 8, "invalid_region_rank")
        count = 1
        for pair in r:
            self.require(isinstance(pair, list) and len(pair) == 2 and
                         all(type(v) is int for v in pair), "invalid_region_coordinate")
            self.require(0 <= pair[0] < pair[1], "invalid_nonempty_region")
            count *= pair[1] - pair[0]
        self.total_cells += count
        if count > 4096 or self.total_cells > 65536:
            self.report("UNKNOWN", "finite_cell_budget", [name], a["storage"])
            return None
        return tuple(product(*(range(lo, hi) for lo, hi in r)))

    def schemas(self):
        p, q = self.p, self.q
        self.require(all(isinstance(x, dict) for x in (p, q, self.c, self.ctx)), "input_not_mapping")
        self.goal = validation_goal(self.ctx)
        self.require(p.get("schema") == q.get("schema") == 1, "unsupported_schema")
        self.require(q.get("compiler_only") is True and q.get("applied_to_IR") is False,
                     "plan_not_compiler_only")
        self.require(isinstance(p.get("tasks"), list) and isinstance(p.get("objects"), dict), "invalid_program")
        self.require(isinstance(p.get("obligations"), list), "invalid_obligations")
        self.require(isinstance(q.get("events"), list) and isinstance(q.get("allocations"), dict), "invalid_plan")
        self.require(isinstance(q.get("bindings"), dict) and isinstance(q.get("task_sources"), dict), "invalid_bindings")
        self.require(isinstance(q.get("dependencies"), list), "invalid_dependencies")
        self.require(q.get("final_consumers") == ["host"], "unsupported_final_consumers")
        if len(p["tasks"]) > 128 or len(q["events"]) > 1024 or len(q["allocations"]) > 512 or len(p["objects"]) > 512:
            self.report("UNKNOWN", "finite_plan_budget")
            return False
        if q.get("program_digest") != digest(p):
            self.report("INVALID", "program_identity_mismatch")
        for t in p["tasks"]:
            self.require(isinstance(t, dict) and isinstance(t.get("name"), str) and bool(t["name"]), "invalid_task")
            n = t["name"]
            self.require(n not in self.tasks, "duplicate_task_identity")
            self.tasks[n] = t
            self.require(isinstance(t.get("origin"), str) and bool(t["origin"]), "invalid_origin")
            self.require(isinstance(t.get("source"), dict) and isinstance(t.get("unknown"), list), "invalid_task_effects")
            self.require(isinstance(t.get("iteration"), list), "invalid_iteration")
            loops = set()
            for pair in t["iteration"]:
                self.require(isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str)
                             and type(pair[1]) is int and pair[1] >= 0 and pair[0] not in loops, "invalid_iteration")
                loops.add(pair[0])
            self.require(isinstance(t.get("operation"), str) and isinstance(t.get("resource"), str), "invalid_operation")
            for field in ("accesses", "states"):
                self.require(isinstance(t.get(field), list), "invalid_effect_list")
                if len(t[field]) > 64:
                    self.report("UNKNOWN", "finite_effect_budget", [n])
                    return False
                for i, a in enumerate(t[field]):
                    self.require(isinstance(a, dict) and set(a) == {"storage", "mode", "space", "region", "may_alias", "native"}, "invalid_access_schema")
                    self.require(isinstance(a["storage"], str) and bool(a["storage"]), "invalid_storage")
                    self.require(type(a["mode"]) is int and a["mode"] in (1, 2, 3), "invalid_access_mode")
                    self.require(type(a["may_alias"]) is bool, "invalid_alias_flag")
                    if field == "states":
                        self.require(a["space"] == "configuration", "invalid_state_space")
                        continue
                    self.require(a["space"] in ("GMEM", "LMEM", "UNKNOWN"), "invalid_address_space")
                    self.require(a["storage"] in p["objects"], "missing_logical_object")
                    obj = p["objects"][a["storage"]]
                    self.require(obj.get("id") == a["storage"] and obj.get("space") == a["space"]
                                 and obj.get("native") == a["native"], "conflicting_object_identity")
                    self.require(type(obj.get("initial")) is bool, "invalid_initial_state")
                    self.require(not obj["initial"] or obj["space"] == "GMEM", "unproven_local_initial_value")
                    self.cells[n, i] = self.region(a, n, i)
                    if a["space"] == "LMEM":
                        bad, gaps = native_metadata(a["native"])
                        for rule in bad:
                            self.report("INVALID", rule, [n], a["storage"])
                        for rule in gaps:
                            self.report("UNKNOWN", rule, [n], a["storage"])
            if q["task_sources"].get(n) != digest(t):
                self.report("INVALID", "task_source_mismatch", [n])
            if not self.unconditional(n):
                self.report("UNKNOWN", "conditional_execution_obligation", [n])
            for obligation in t["unknown"]:
                self.report("UNKNOWN", "unknown_semantic_effect", [n], detail=obligation,
                            condition="effects evidence; waits cannot erase semantic uncertainty")
        identities = [(t["origin"], tuple(tuple(x) for x in t["iteration"])) for t in p["tasks"]]
        self.require(len(set(identities)) == len(identities), "duplicate_origin_iteration_identity")
        self.require(set(q["task_sources"]) == set(self.tasks) == set(q["bindings"]), "task_mapping_mismatch")
        for gap in p["obligations"]:
            self.report("UNKNOWN", "program_obligation", detail=gap)
        self.require(p.get("scope") == self.ctx.get("scope"), "program_scope_mismatch")
        bad, gaps = check_contract(self.c, self.ctx)
        for rule in bad:
            self.report("INVALID", rule)
        for rule in gaps:
            self.report("UNKNOWN", rule)
        if 'provider' in self.c:
            from .rv_loop_lowering import copy_loop_geometry
            try:
                if self.c['provider'].get('version') == 'atomic-model-copy-issue-fields-v1':
                    from .rv_copy_contracts import copy_subset
                    if copy_subset(p) != self.c['provider']['configuration_states']:
                        raise ValueError('configuration state identity changed')
                else:
                    copy_loop_geometry(p)
                if self.c['provider']['program_digest'] != digest(p):
                    raise ValueError('program identity changed')
            except (ValueError, KeyError, TypeError, IndexError):
                self.report('INVALID','model_provider_program_scope_mismatch')
                return False
        # Never interpret a synthetic or mismatched contract after schema errors.
        if bad:
            return False
        from .rv_descriptor_check import verify_bindings
        self.load_tr = verify_bindings(p, q, self.c, self.ctx)
        if known(self.c.get("facts", {}).get("effects_complete"), self.c) is not True:
            self.report("UNKNOWN", "complete_effects_contract_missing")
        for t in p["tasks"]:
            cls = known(self.c["instruction_classes"].get(t["operation"]), self.c)
            if cls is not None and cls != t["resource"]:
                self.report("INVALID", "operation_instruction_class_mismatch", [t["name"]])
            elif cls is None:
                self.report("UNKNOWN", "instruction_class_contract_missing", [t["name"]])
            if known(self.c.get("operation_effects", {}).get(t["operation"]), self.c) is not True:
                self.report("UNKNOWN", "operation_contract_missing", [t["name"]], detail=t["operation"])
        self.resources, bad, gaps = bounds(p, self.ctx)
        for rule in bad:
            self.report("INVALID", rule)
        for rule in gaps:
            self.report("UNKNOWN", rule)
        seen_versions = set()
        native_identities = {}
        for aid, alloc in q["allocations"].items():
            self.require(isinstance(aid, str) and isinstance(alloc, dict), "invalid_allocation")
            self.require(alloc.get("object") in p["objects"], "allocation_object_mismatch")
            obj = p["objects"][alloc["object"]]
            self.require(type(alloc.get("version")) is int and alloc["version"] >= 0, "invalid_buffer_version")
            version = (alloc["object"], alloc["version"])
            self.require(version not in seen_versions, "duplicate_allocation_version_identity")
            seen_versions.add(version)
            self.require(alloc.get("space") == obj["space"], "allocation_space_mismatch")
            if alloc["space"] == "GMEM" and alloc["version"] != 0:
                self.report("INVALID", "external_interface_version_changed", storage=aid)
            if alloc["space"] == "LMEM":
                bad, gaps = native_metadata(alloc.get("native"))
                for rule in bad:
                    self.report("INVALID", rule, storage=aid)
                for rule in gaps:
                    self.report("UNKNOWN", rule, storage=aid)
                base, new = obj.get("native"), alloc.get("native")
                if base and base.get("allocation") is not None:
                    native_id = base["allocation"]
                    self.require(isinstance(native_id, str) and bool(native_id), "invalid_native_allocation_identity")
                    if native_id in native_identities and native_identities[native_id][0] != alloc["object"]:
                        previous, old_native = native_identities[native_id]
                        geometry = ("address", "bytes_per_lane", "lanes", "layout", "alignment")
                        if any(old_native.get(k) != base.get(k) for k in geometry):
                            self.report("INVALID", "conflicting_native_allocation_identity", storage=native_id)
                        else:
                            self.report("UNKNOWN", "shared_native_identity_requires_view_map", storage=native_id)
                    native_identities[native_id] = (alloc["object"], base)
                if base and new and not bad:
                    # Address/version can change in a hypothetical plan. Geometry
                    # cannot be silently changed; the native allocator remains authoritative.
                    for key in ("bytes_per_lane", "lanes", "layout", "alignment", "bank_bytes", "bank_count", "capacity_per_lane", "padding"):
                        if base.get(key) != new.get(key):
                            self.report("INVALID", "native_geometry_changed", storage=aid, detail=key)
                if new and not native_metadata(new)[0]:
                    address, size = new.get("address"), new.get("bytes_per_lane")
                    if address is not None and size is not None:
                        cap = self.resources['capacity']
                        if cap is not None and address + size > cap:
                            self.report("INVALID", "address_exceeds_trusted_capacity", storage=aid)
                        for lo, hi in self.resources['reserved'] or ():
                            if address < hi and lo < address + size:
                                self.report("INVALID", "allocation_hits_reserved_area", storage=aid)
            elif alloc.get("native") is not None:
                self.report("UNKNOWN", "unsupported_nonlocal_native_mapping", storage=aid)
        family_addresses = defaultdict(set)
        for aid, allocation in q['allocations'].items():
            obj=p['objects'][allocation['object']]
            if obj['space']=='LMEM' and allocation.get('native'):
                family=(obj.get('native') or {}).get('input_lexical_scope') or allocation['object']
                address=allocation['native'].get('address')
                if type(address) is int:family_addresses[family].add(address)
        if any(len(xs)>2 for xs in family_addresses.values()):
            self.report('INVALID','input_allocation_family_slot_limit_exceeded')
        versions = Counter(obj for obj, _ in seen_versions if p["objects"][obj]["space"] == "LMEM")
        if any(n > self.resources['versions'] for n in versions.values()):
            self.report("INVALID", "local_version_limit_exceeded")
        for t in p["tasks"]:
            bindings = q["bindings"][t["name"]]
            self.require(isinstance(bindings, list) and len(bindings) == len(t["accesses"]), "invalid_binding_count")
            for a, aid in zip(t["accesses"], bindings):
                self.require(isinstance(aid, str) and aid in q["allocations"], "missing_allocation")
                self.require(q["allocations"][aid]["object"] == a["storage"], "binding_object_mismatch")
        return True

    def semantics(self):
        """Independent bounded cell history, NOT the producer's region graph."""
        history, contents, state_definitions = defaultdict(list), {}, {}
        order = []
        for event in self.q["events"]:
            self.require(isinstance(event, dict), "invalid_event")
            if event.get("kind") == "issue":
                order.append(event.get("task"))
        counts = Counter(order)
        for name in self.tasks:
            if counts[name] != 1:
                self.report("INVALID", "task_missing_or_duplicated", [name], detail=counts[name])
        for name in counts:
            if name not in self.tasks:
                self.report("INVALID", "unknown_task_instance", detail=name)
        self.original_order = order == list(self.tasks)
        pos = {name: i for i, name in enumerate(order)}
        def add_edge(a, b, kind, storage):
            ta, tb = self.tasks[a], self.tasks[b]
            it_b = dict(tb["iteration"])
            delta = tuple((k, it_b[k] - v) for k, v in ta["iteration"] if k in it_b)
            if self.unconditional(a) and self.unconditional(b):
                self.required.add((a, b, kind, storage, delta))
            else:
                self.report("UNKNOWN", "conditional_semantic_order", [a, b], storage, detail=kind)
        for t in self.p["tasks"]:
            n = t["name"]
            for state in t["states"]:
                if state["mode"] == 1:
                    self.config_definitions[n, state["storage"]] = state_definitions.get(state["storage"])
                if state["mode"] & 2:
                    state_definitions[state["storage"]] = n
            # All operands read their pre-operation values, including in-place add.
            for i, a in enumerate(t["accesses"]):
                cells = self.cells[n, i]
                if cells is None:
                    continue
                for cell in cells:
                    key = (a["storage"], cell)
                    for prior, mode in history[key]:
                        if prior != n:
                            for kind, yes in (("RAW", mode & 2 and a["mode"] & 1),
                                              ("WAR", mode & 1 and a["mode"] & 2),
                                              ("WAW", mode & 2 and a["mode"] & 2)):
                                if yes:
                                    add_edge(prior, n, kind, a["storage"])
                    if a["mode"] & 1:
                        initial = ("external", a["storage"]) if self.p["objects"][a["storage"]]["initial"] else None
                        self.expected[n, i, cell] = contents.get(key, initial)
            for i, a in enumerate(t["accesses"]):
                for cell in self.cells[n, i] or ():
                    key = (a["storage"], cell)
                    history[key].append((n, a["mode"]))
                    if a["mode"] & 2:
                        contents[key] = ("task", n)
        # Numerical groups are explicit original semantics, not an engine-name rule.
        groups = defaultdict(list)
        for t in self.p["tasks"]:
            group = t["source"].get("numerical_order_group")
            if group:
                for prior in groups[group]:
                    add_edge(prior, t["name"], "numerical_order", group)
                groups[group].append(t["name"])
        claims = set()
        for edge in self.q["dependencies"]:
            self.require(isinstance(edge, dict), "invalid_dependency")
            self.require(edge.get("source") in self.tasks and edge.get("destination") in self.tasks, "dependency_task_mismatch")
            self.require(isinstance(edge.get("distance"), list), "invalid_dependency_distance")
            d = edge["distance"]
            self.require(all(isinstance(x, list) and len(x) == 2 and isinstance(x[0], str) and type(x[1]) is int for x in d), "invalid_dependency_distance")
            a, b = self.tasks[edge["source"]], self.tasks[edge["destination"]]
            want = [[k, dict(b["iteration"])[k] - v] for k, v in a["iteration"] if k in dict(b["iteration"])]
            if d != want:
                self.report("INVALID", "dependency_distance_changed", [a["name"], b["name"]], edge.get("storage"), detail={"expected": want, "actual": d})
            if edge.get("certainty") == "exact":
                claims.add((a["name"], b["name"], edge.get("kind"), edge.get("storage"), tuple(tuple(x) for x in d)))
        for a, b, kind, storage, delta in sorted(self.required):
            if (a, b, kind, storage, delta) not in claims:
                self.report("INVALID", "required_dependency_missing_or_changed", [a, b], storage, detail={"kind": kind, "distance": delta})
            if pos.get(a, -1) >= pos.get(b, -1):
                # Audit dependencies remain immutable. Only a local storage
                # anti/output dependency may be discharged by version binding
                # AND the subsequent independent value/lifetime interpreter.
                pairs = []
                if kind in ("WAR", "WAW") and self.p["objects"].get(storage, {}).get("space") == "LMEM":
                    for i, x in enumerate(self.tasks[a]["accesses"]):
                        for j, y in enumerate(self.tasks[b]["accesses"]):
                            if x["storage"] != storage or y["storage"] != storage:
                                continue
                            if not y["mode"] & 2 or not x["mode"] & (1 if kind == "WAR" else 2):
                                continue
                            if region_relation(x["region"],y["region"]) == "proven_disjoint":
                                continue
                            pairs.append((self.q["bindings"][a][i], self.q["bindings"][b][j]))
                if pairs and all(x != y for x, y in pairs):
                    self.renaming.append({"source":a,"destination":b,"kind":kind,"storage":storage,
                                          "distance":delta,"bindings":pairs,
                                          "proof": "conditional on independently checked reaching values, resources and lifetimes"})
                else:
                    self.report("INVALID", "original_semantic_order_violated", [a, b], storage, detail={"kind": kind, "distance": delta})
        self.value_flow = [{"reader":n,"access":i,"cell":cell,"original_value":value}
                           for (n,i,cell),value in self.expected.items()]
        # Alias uncertainty cannot become independence even with all waits.
        accesses = [(t["name"], a) for t in self.p["tasks"] for a in t["accesses"]]
        for i, (n, a) in enumerate(accesses):
            for m, b in accesses[i + 1:]:
                if n == m or not (a["mode"] & 2 or b["mode"] & 2):
                    continue
                if a["storage"] != b["storage"] and (a["space"] == "UNKNOWN" or b["space"] == "UNKNOWN" or
                        (a["space"] == b["space"] and (a["may_alias"] or b["may_alias"]))):
                    self.report("UNKNOWN", "possible_alias_semantics", [n, m], a["storage"] + ":" + b["storage"])

    def events(self):
        leases, cfg_leases, configured, issued, released = [], defaultdict(list), {}, {}, set()
        configuration_events = set()
        contents, clobbered = {}, set()
        facts = self.c.get("facts", {})
        async_known = known(facts.get("asynchronous"), self.c) is True
        capture = known(facts.get("configuration_capture_at_issue"), self.c)
        serial = True
        def need(ok, rule, names, storage, condition, exact=True):
            exact = exact and all(self.unconditional(n) for n in names)
            if ok:
                return
            self.report("INVALID" if async_known and exact and ok is False else "UNKNOWN", rule, names, storage, condition)
        def default_value(aid):
            alloc = self.q["allocations"][aid]
            obj = self.p["objects"][alloc["object"]]
            return ("external", alloc["object"]) if obj["initial"] and alloc["version"] == 0 and aid not in clobbered else None
        def check_budget(event_index):
            active = set()
            pending = [n for n, rights in issued.items() if rights['done'] is not True]
            self.metrics['peak_in_flight_tasks'] = max(self.metrics['peak_in_flight_tasks'], len(pending))
            for cls, bound in self.resources.get('class_outstanding', {}).items():
                active_class = [n for n in pending if self.tasks[n]['resource'] == cls]
                if len(active_class) > bound:
                    certain = async_known and sum(issued[n]['done'] is False and self.unconditional(n)
                                                  for n in active_class) > bound
                    self.report('INVALID' if certain else 'UNKNOWN', 'class_command_limit_exceeded',
                                active_class, detail={'event': event_index, 'class': cls, 'limit': bound})
            credit = self.resources.get('outstanding')
            if credit is not None and len(pending) > credit:
                definite = [n for n in pending if issued[n]['done'] is False and self.unconditional(n)]
                certain_pending = async_known and len(definite) > credit
                self.report('INVALID' if certain_pending else 'UNKNOWN', 'outstanding_command_limit_exceeded', pending,
                            detail={'event':event_index, 'outstanding':len(pending), 'limit':credit})
            certain = async_known
            for lease in leases:
                a, rights = lease['access'], lease['rights']
                if not self.unconditional(rights['task']) or any(rights[k] is None for k in ('source_free','done','target_free')):
                    certain = False
                if ((a['mode'] & 1 and not rights['source_free']) or
                        (a['mode'] & 2 and not (rights['done'] and rights['target_free']))):
                    active.add(lease['allocation'])
            for (n, i, cell), expected in self.expected.items():
                if n in issued or expected is None:
                    continue
                aid = self.q['bindings'][n][i]
                if contents.get((aid,cell)) == expected:
                    active.add(aid)
            intervals, geometry = [], set()
            for aid in active:
                alloc = self.q['allocations'][aid]
                if alloc['space'] != 'LMEM':
                    continue
                native = alloc['native']
                bad, gaps = native_metadata(native)
                if bad or gaps:
                    self.metrics["live_bytes_complete"] = False
                    continue
                geometry.add((native['layout'], native['lanes'], native.get('bank_bytes'), native.get('bank_count')))
                intervals.append((native['address'], native['address'] + native['bytes_per_lane']))
            if len(geometry) > 1:
                self.metrics['live_bytes_complete'] = False
                self.report('UNKNOWN','incomparable_budget_geometry')
                return
            occupied = union_bytes(intervals)
            self.metrics['peak_live_bytes_per_lane'] = max(self.metrics['peak_live_bytes_per_lane'],occupied)
            self.metrics['peak_in_flight_tasks'] = max(self.metrics['peak_in_flight_tasks'],sum(not x['done'] for x in issued.values()))
            limit = self.resources['budget']
            if limit is not None and occupied > limit:
                self.report('INVALID' if certain else 'UNKNOWN','live_allocation_budget_exceeded',storage=','.join(sorted(active)),
                            detail={'event':event_index,'occupied_per_lane':occupied,'budget_per_lane':limit})
            if not certain:self.metrics['live_bytes_complete'] = False
            self.trace.append({'kind':'live_reservations','event':event_index,'allocations':sorted(active),'bytes_per_lane':occupied})
        for event_index, e in enumerate(self.q["events"]):
            self.event_index = event_index
            kind = e.get("kind")
            if kind in ("issue", "configure"):
                n = e.get("task")
                self.require(n in self.tasks, "event_task_mismatch")
                t = self.tasks[n]
                if n in self.load_tr:
                    # Only physical configuration leases change. Leave the
                    # source reaching definitions and all data bindings intact.
                    t = dict(t, states=[dict(s, storage="state:TR" + str(self.load_tr[n]))
                                        if s["storage"] == "state:TR9" else s for s in t["states"]])
                if kind == "configure":
                    self.require(n not in configuration_events, "duplicate_configuration_event")
                    configuration_events.add(n)
                    for state in t["states"]:
                        if not state["mode"] & 2:
                            continue
                        for lease in cfg_leases[state["storage"]]:
                            need(lease["cfg_free"], "configuration_overwritten_in_flight", [lease["task"], n],
                                 state["storage"], "configuration captured or configuration_reusable wait")
                        # Record the latest writer. An intervening write can
                        # invalidate a configuration before its task even issues.
                        configured[state["storage"]] = n
                    continue
                if n in issued:
                    continue  # duplicate diagnosed above; do not double reserve
                if any(s['done'] is not True for s in issued.values()): serial = False
                if self.goal['scope']=='kernel' and self.goal['serial_original_storage']:
                    for prior in issued.values():
                        need(prior['done'], 'serial_scope_predecessor_not_complete', [prior['task'], n],
                             None, 'execution_complete before next serial issue')
                for a, b, dependency, storage, _ in self.required:
                    if b == n and dependency == 'numerical_order':
                        need(issued.get(a, {}).get('done', False), 'numerical_predecessor_not_complete',
                             [a, n], storage, 'execution_complete for explicit original numerical order')
                rights = {"task": n, "done": False, "source_free": False, "target_free": False,
                          "visible": [], "visibility_unknown": False, "cfg_free": capture if capture is not None else None}
                # Events describe returned calls. Only the explicitly admitted
                # configuration fields are released; no data/completion right
                # follows from copying a descriptor into a command.
                if returned_configuration(t, self.p, self.c):
                    rights['cfg_free'] = True
                issued[n] = rights
                for state in t["states"]:
                    if state["mode"] & 2 and configured.get(state["storage"]) != n:
                        self.report("INVALID", "configuration_definition_lost", [n], state["storage"])
                    elif state["mode"] == 1:
                        expected = self.config_definitions[n, state["storage"]]
                        if expected is None:
                            self.report("UNKNOWN", "initial_configuration_unknown", [n], state["storage"])
                        elif configured.get(state["storage"]) != expected:
                            self.report("INVALID" if self.unconditional(n) and self.unconditional(expected) else "UNKNOWN",
                                        "wrong_configuration_version", [expected, n], state["storage"])
                    if state["mode"] & 1:
                        cfg_leases[state["storage"]].append(rights)
                bindings = self.q["bindings"][n]
                for i, (a, aid) in enumerate(zip(t["accesses"], bindings)):
                    if aid in released:
                        self.report("INVALID", "use_after_release", [n], aid)
                    for lease in leases:
                        old, old_id, status = lease["access"], lease["allocation"], lease["rights"]
                        if status["task"] == n:
                            continue
                        relation = self.relation(old, a, old_id, aid)
                        if relation in ("proven_disjoint", "not_applicable"):
                            continue
                        exact = relation == "overlap"
                        pair = [status["task"], n]
                        label = old_id + ":" + aid
                        if old["mode"] & 1 and a["mode"] & 2:
                            need(status["source_free"], "source_overwrite_before_release", pair, label, "source_reusable", exact)
                        reaching = (old_id != aid or self.cells[n, i] is None or
                                    any(self.expected.get((n, i, cell)) == ("task", status["task"]) for cell in self.cells[n, i]))
                        if old["mode"] & 2 and a["mode"] & 1 and reaching:
                            need(True if "device" in status["visible"] else None if status["visibility_unknown"] else False, "read_before_target_visible", pair, label, "target_visible_to:device", exact)
                        if old["mode"] & 2 and a["mode"] & 2:
                            need(status["target_free"] and status["done"], "target_overwrite_in_flight", pair, label,
                                 "execution_complete AND target_reusable", exact)
                    if a["mode"] & 1:
                        for cell in self.cells[n, i] or ():
                            expected = self.expected[n, i, cell]
                            actual = contents.get((aid, cell), default_value(aid))
                            if expected is not None and expected[0] == "task" and not self.unconditional(expected[1]):
                                self.report("UNKNOWN", "conditional_reaching_definition", [expected[1], n], aid)
                            if expected is None:
                                self.report("INVALID" if known(facts.get("effects_complete"), self.c) is True and not t["unknown"] and self.unconditional(n)
                                            else "UNKNOWN", "read_before_definition", [n], aid)
                            elif actual != expected:
                                self.report("INVALID" if self.unconditional(n) and (expected[0] == "external" or self.unconditional(expected[1]))
                                            else "UNKNOWN", "wrong_value_or_version", [n], aid,
                                            detail={"expected_writer": expected, "actual_writer": actual, "cell": cell})
                # Writes take effect in the semantic value map AFTER all reads.
                # That is not a completion fact; reservations remain in flight.
                for i, (a, aid) in enumerate(zip(t["accesses"], bindings)):
                    if a["mode"] & 2:
                        for old in leases:
                            oid = old["allocation"]
                            if oid == aid:
                                continue
                            rel = self.relation(old["access"], a, oid, aid)
                            if rel == "overlap":
                                clobbered.add(oid)
                                contents = {k: v for k, v in contents.items() if k[0] != oid}
                            elif rel not in ("proven_disjoint", "not_applicable"):
                                self.report("UNKNOWN", "physical_value_preservation", [old["rights"]["task"], n], oid + ":" + aid,
                                            "exact lane/bank access map; envelope alone does not prove overwritten cells")
                        for cell in self.cells[n, i] or ():
                            contents[aid, cell] = ("task", n)
                    leases.append({"access": a, "allocation": aid, "rights": rights})
                self.trace.append({"event": event_index, "kind": "issue", "task": n, "allocations": bindings,
                                   "completion": "not inferred from issue"})
            elif kind == "wait":
                self.metrics["wait_events"] += 1
                covers = e.get("covers")
                self.require(isinstance(covers, list) and all(isinstance(x, str) for x in covers)
                             and len(covers) == len(set(covers)), "invalid_wait_coverage")
                rule = self.c.get("waits", {}).get(e.get("rule"))
                if rule is None:
                    self.report("UNKNOWN", "unknown_wait_rule", detail=e.get("rule"))
                    continue
                if rule.get("coverage") == "all_prior_tasks" and set(covers) != set(issued):
                    self.report("INVALID", "global_wait_coverage_mismatch", detail={"declared":covers,"required":list(issued)})
                    continue  # Do not grant selective rights for a global-only wait.
                for n in covers:
                    if n not in issued:
                        self.report("INVALID", "wait_does_not_cover_prior_issue", [n])
                        continue
                    if self.tasks[n]["resource"] not in rule["classes"]:
                        self.report("INVALID", "wait_instruction_class_mismatch", [n])
                        continue
                    s = issued[n]
                    for field, prop in (("execution_complete", "done"), ("source_reusable", "source_free"),
                                        ("target_reusable", "target_free"), ("configuration_reusable", "cfg_free")):
                        value = known(rule["facts"].get(field), self.c)
                        if value is True:
                            s[prop] = True
                        elif value is None and s[prop] is False:
                            s[prop] = None
                    visible = known(rule["facts"].get("target_visible_to"), self.c)
                    if isinstance(visible, list):
                        s["visible"] = sorted(set(s["visible"] + visible))
                        if 'provider' in self.c:
                            # A partial model guarantee is not a negative claim
                            # about consumers outside its admitted visibility set.
                            s['visibility_unknown'] = True
                    else:
                        s["visibility_unknown"] = True
                self.trace.append({"event": event_index, "kind": "wait", "covers": covers,
                                   "semantic_unknowns_retained": True})
            elif kind == "release":
                aid = e.get("allocation")
                self.require(aid in self.q["allocations"], "release_unknown_allocation")
                if aid in released:
                    self.report("INVALID", "duplicate_release", storage=aid)
                for lease in leases:
                    if lease["allocation"] != aid:
                        continue
                    a, s = lease["access"], lease["rights"]
                    if a["mode"] & 1:
                        need(s["source_free"], "release_with_active_consumer", [s["task"]], aid, "source_reusable for EVERY consumer")
                    if a["mode"] & 2:
                        need(s["done"] and s["target_free"], "release_with_pending_write", [s["task"]], aid, "execution_complete AND target_reusable")
                released.add(aid)
            else:
                self.report("UNKNOWN", "unsupported_plan_event", detail=kind)
            check_budget(event_index)
        self.event_index = len(self.q['events'])
        for n, s in issued.items():
            need(s["done"], "completion_not_established", [n], None, "execution_complete")
            if self.goal['scope']=='full_chain' and any(a["space"] == "GMEM" and a["mode"] & 2 for a in self.tasks[n]["accesses"]):
                need(True if "host" in s["visible"] else None if s["visibility_unknown"] else False, "final_output_not_visible", [n], None, "target_visible_to:host")
        if self.goal['scope']=='kernel':
            # Kernel return ends local allocation/configuration ownership. These
            # obligations cannot be transferred to the host visibility boundary.
            for lease in leases:
                a,s,aid=lease['access'],lease['rights'],lease['allocation']
                if a['mode'] & 1:
                    need(s['source_free'],'kernel_exit_pending_source',[s['task']],aid,'source_reusable')
                if a['mode'] & 2:
                    need(False if False in (s['done'], s['target_free']) else None if None in (s['done'], s['target_free']) else True,'kernel_exit_pending_write',[s['task']],aid,'execution_complete AND target_reusable')
            for state,users in cfg_leases.items():
                for s in users:
                    need(s['cfg_free'],'kernel_exit_pending_configuration',[s['task']],state,'configuration captured or configuration_reusable')
            for n,s in issued.items():
                for i,a in enumerate(self.tasks[n]['accesses']):
                    if a['space']!='GMEM' or not a['mode'] & 2: continue
                    aid=self.q['bindings'][n][i]
                    cells=self.cells[n,i]
                    final_cells=None if cells is None else [list(cell) for cell in cells if contents.get((aid,cell))==('task',n)]
                    if final_cells==[]:continue
                    self.handoff_outputs.append({'object':a['storage'],'allocation':aid,
                        'version':self.q['allocations'][aid]['version'],'region':a['region'],
                        'final_cells':final_cells,'final_producer':n,'origin':self.tasks[n]['origin'],
                        'kernel_guarantees':dict(s),'host_required':['host_visibility'] if 'host' not in s['visible'] else [],
                        'target_reuse_before_host_overwrite':s['target_free']})
        self.serial_completion_proved=serial and all(s['done'] is True for s in issued.values())
        self.trace.append({"kind": "final_reservations", "tasks": list(issued.values()), "released": sorted(released)})

    def run(self):
        if self.schemas():
            self.semantics()
            self.events()
            if self.goal['scope']=='kernel' and self.goal['serial_original_storage']:
                unchanged=(self.original_order and all(a['version']==0 and a['native']==self.p['objects'][a['object']]['native']
                    for a in self.q['allocations'].values()))
                if not unchanged:self.report('INVALID','serial_scope_storage_or_order_changed')
                if unchanged and self.serial_completion_proved:
                    # This is a structural demand bound, NOT a queue-capacity
                    # fact. Other unknown resources/effects are retained.
                    self.unknown=[r for r in self.unknown if r['rule'] not in
                                  ('resource_unknown:outstanding_commands','outstanding_definition_unknown')]


def verify_plan(program, plan, contract, context):
    """Return INVALID > UNKNOWN > VALID_UNDER_CONTRACT, with snapshot binding.

    No evidence from this API is a device permission or production scheduling
    enablement. In M2 all real completion/capture semantics remain unadmitted.
    """
    fingerprints = ()
    try:
        fingerprints = tuple(digest(x) for x in (program, plan, contract, context))
        args = [json.loads(json.dumps(x, allow_nan=False)) for x in (program, plan, contract, context)]
    except (TypeError, ValueError) as exc:
        payload = {"status": "INVALID", "violations": [{"rule": "non_json_input", "detail": str(exc)}],
                   "obligations": [], "original_order_preserved": False, "backend_mapping": "UNKNOWN",
                   "hardware_execution_evidence": False, "compiler_only": True}
        return ValidationResult(json.dumps(payload, sort_keys=True), fingerprints)
    checker = _Checker(*args)
    try:
        checker.run()
    except _InputError as exc:
        checker.report("INVALID", str(exc))
    except (TypeError, KeyError, AttributeError, ValueError) as exc:
        # Malformed external plan data must never be accepted or crash lowering.
        checker.report("INVALID", "malformed_input", detail=type(exc).__name__ + ": " + str(exc))
    for proof in checker.renaming:
        proof['status'] = 'REJECTED' if checker.invalid else 'UNRESOLVED' if checker.unknown else 'PROVEN_UNDER_CONTRACT'
    payload = {"schema": 1,
               "status": "INVALID" if checker.invalid else "UNKNOWN" if checker.unknown else "VALID_UNDER_CONTRACT",
               "violations": checker.invalid, "obligations": checker.unknown,
               "original_order_preserved": checker.original_order,
               "backend_mapping": "NOT_APPLICABLE_SYNTHETIC" if isinstance(args[2], dict) and args[2].get("kind") == "synthetic" else "UNKNOWN",
               "hardware_execution_evidence": False, "compiler_only": True,
               "contract_id": args[2].get("id") if isinstance(args[2], dict) else None,
               "scope": args[3].get("scope") if isinstance(args[3], dict) else None,
               "lifecycle_events": checker.trace, "input_fingerprints": fingerprints,
               "renaming_checks": checker.renaming, "value_flow": checker.value_flow,
               "structural_metrics": checker.metrics,
               "metrics_domain": "declared finite model; not hardware timing or engine overlap",
               "outstanding_definition": "issued without established execution completion; not executing engines",
               "resource_limits": checker.resources,
               "validation_goal": checker.goal,
               "derived_serial_demand": {"max_outstanding":1,"hardware_capacity_claim":False,
                   "basis":"prior operation completion proved before each issue and at exit"} if checker.serial_completion_proved else None,
               "summary": "Finite contract-relative check; no plan applied, no performance or hardware conclusion."}
    if checker.goal and checker.goal['scope']=='kernel':
        payload['host_handoff']={'schema':1,'inputs':list(fingerprints),'code_identity':checker.goal['code_identity'],
            'outputs':checker.handoff_outputs,'kernel_status':payload['status'],
            'host_status':'NO_VALID_KERNEL_HANDOFF' if checker.invalid else 'UNPROVEN' if any(x['host_required'] for x in checker.handoff_outputs) else 'ESTABLISHED_UNDER_CONTRACT_ONLY',
            'kernel_obligations_retained':checker.unknown,'kernel_violations_retained':checker.invalid,'execution_allowed':False,'full_chain_ready':False,
            'meaning':'kernel validation does not verify a host runtime or authorize execution'}
    return ValidationResult(json.dumps(payload, sort_keys=True), fingerprints)
