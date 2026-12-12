# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Small compiler-only capability vocabulary. No runtime or SDK imports.

Only an exact, partial model Copy provider is admitted for non-synthetic facts.
Evidence labels are not credentials: user-supplied strings/booleans cannot
establish a hardware guarantee. Synthetic facts require a synthetic context.
"""
from copy import deepcopy
import hashlib
import json

STATUSES = ("EVIDENCE_SUPPORTED", "LIMITED_OBSERVATION", "SYNTHETIC", "UNKNOWN")
SCOPE_KEYS = ("target", "programming_model", "sdk_id", "code_id", "runtime_mode")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def fact(value=None, status="UNKNOWN", evidence=()):
    return {"value": value, "status": status, "evidence": list(evidence)}


def unknown_contract(scope, operations=()):
    return {
        "schema": 1, "id": "rv-unadmitted-completion-v1", "kind": "real",
        "scope": deepcopy(scope),
        "instruction_classes": {op: fact() for op in operations},
        "operation_effects": {op: fact("compiler-visible effects only", "LIMITED_OBSERVATION",
                                        ["current IR and emitted C sidecar"]) for op in operations},
        "facts": {name: fact() for name in ("effects_complete", "asynchronous", "issue_order",
                    "configuration_capture_at_issue", "physical_resource_mapping", "backend_mapping")},
        "waits": {"all": {"coverage": "explicit_prior_tasks", "classes": ["tensor_dma", "tensor_arithmetic"],
                           "facts": {name: fact() for name in ("execution_complete", "source_reusable",
                                      "target_reusable", "target_visible_to", "configuration_reusable")}}},
    }


def synthetic_contract(scope, operations=("copy", "add"), *, wait_coverage="explicit_prior_tasks"):
    """Explicit offline fixture. Rejectable even if copied onto a real target."""
    c = unknown_contract(scope, operations)
    c.update(id="synthetic-async-test-v1", kind="synthetic")
    c["waits"]["all"]["coverage"] = wait_coverage
    c["instruction_classes"] = {op: fact("tensor_dma" if op == "copy" else "tensor_arithmetic" if op == "add" else None,
                                             "SYNTHETIC", ["test assumption"]) for op in operations}
    c["operation_effects"] = {op: fact(True, "SYNTHETIC", ["test assumption"]) for op in operations}
    c["facts"] = {name: fact(value, "SYNTHETIC", ["test assumption"]) for name, value in {
        "effects_complete": True, "asynchronous": True, "issue_order": "submission_only",
        "configuration_capture_at_issue": False, "physical_resource_mapping": None,
        "backend_mapping": False}.items()}
    c["waits"]["all"]["facts"] = {name: fact(value, "SYNTHETIC", ["test assumption"]) for name, value in {
        "execution_complete": True, "source_reusable": True, "target_reusable": True,
        "target_visible_to": ["device", "host"], "configuration_reusable": True}.items()}
    return c


def check_contract(contract, context):
    """Validate labels/values/scope before interpreting any asserted facts."""
    invalid, unknown = [], []
    if not isinstance(contract, dict) or not isinstance(context, dict):
        return ["invalid_contract_schema"], []
    if contract.get("schema") != 1 or contract.get("kind") not in ("real", "synthetic"):
        invalid.append("invalid_contract_schema")
    scope = contract.get("scope", {})
    if not isinstance(scope, dict) or not isinstance(context.get("scope"), dict):
        return ["invalid_scope_schema"], []
    if set(scope) != set(SCOPE_KEYS) or set(context["scope"]) != set(SCOPE_KEYS):
        invalid.append("incomplete_scope_schema")
    elif scope != context["scope"]:
        invalid.append("target_sdk_code_or_mode_mismatch")
    if any(v is not None and not isinstance(v, str) for v in scope.values()):
        invalid.append("invalid_scope_value")
    synthetic_context = (context.get("domain") == "synthetic_test" and
                         str(scope.get("target", "")).startswith("synthetic:") and
                         scope.get("runtime_mode") == "synthetic")
    if contract.get("kind") == "synthetic" and not synthetic_context:
        invalid.append("synthetic_contract_on_real_target")
    if contract.get("kind") == "real" and context.get("domain") != "real":
        invalid.append("contract_domain_mismatch")
    for key in SCOPE_KEYS:
        if scope.get(key) in (None, "", "UNKNOWN"):
            unknown.append("unbound_scope:" + key)
    for field in ("facts", "operation_effects", "instruction_classes", "waits"):
        if not isinstance(contract.get(field), dict):
            return invalid + ["invalid_contract_" + field], unknown
    all_facts = (list(contract["facts"].items()) + [("operation_effect", f) for f in contract["operation_effects"].values()]
                 + [("instruction_class", f) for f in contract["instruction_classes"].values()])
    for wait in contract["waits"].values():
        if not isinstance(wait, dict) or not isinstance(wait.get("facts"), dict):
            return invalid + ["invalid_wait_schema"], unknown
        if wait.get("coverage") not in ("explicit_prior_tasks", "all_prior_tasks"):
            invalid.append("unsupported_wait_coverage")
        if not isinstance(wait.get("classes"), list) or not all(isinstance(x, str) for x in wait["classes"]):
            invalid.append("invalid_wait_classes")
        all_facts.extend(wait["facts"].items())
    booleans = {"effects_complete", "asynchronous", "configuration_capture_at_issue", "backend_mapping",
                "execution_complete", "source_reusable", "target_reusable", "configuration_reusable"}
    for name, f in all_facts:
        if (not isinstance(f, dict) or f.get("status") not in STATUSES or not isinstance(f.get("evidence"), list)
                or not all(isinstance(x, str) and x for x in f["evidence"])):
            invalid.append("invalid_fact")
            continue
        if f["status"] == "SYNTHETIC" and contract.get("kind") != "synthetic":
            invalid.append("synthetic_fact_on_real_target")
        v = f.get("value")
        if name == "instruction_class" and v is not None and not isinstance(v, str):
            invalid.append("invalid_instruction_class")
        if name in booleans and v is not None and type(v) is not bool:
            invalid.append("invalid_fact_value:" + name)
        if name == "target_visible_to" and v is not None and (not isinstance(v, list) or
                not all(x in ("device", "host") for x in v)):
            invalid.append("invalid_fact_value:target_visible_to")
        if name == "issue_order" and v not in (None, "submission_only"):
            unknown.append("unsupported_issue_order_contract")
        if name == 'configuration_read_complete_on_issue_return' and v is not None and (
                not isinstance(v, list) or not all(isinstance(x, str) and x.startswith('state:') for x in v)
                or len(set(v)) != len(v)):
            invalid.append('invalid_configuration_read_complete_states')
    if 'provider' in contract:
        from .rv_model_contracts import valid_provider
        if not valid_provider(contract, context): invalid.append('model_provider_identity_or_conditions_mismatch')
    return sorted(set(invalid)), sorted(set(unknown))


def known(f, contract):
    """Synthetic fixtures or exact reviewed model fields; no label-only trust.

    Board facts remain unadmitted. Partial model rights do not establish complete
    effects, host visibility, capture-at-issue or general resource capabilities.
    """
    if (isinstance(f, dict) and contract.get("kind") == "synthetic" and
            f.get("status") == "SYNTHETIC" and f.get("evidence")):
        return f.get("value")
    if isinstance(f, dict) and 'provider' in contract:
        from .rv_model_contracts import admitted_value
        return admitted_value(f, contract)
    return None


def returned_configuration(task, program, contract):
    """Field-level release on issue return, separate from data and credits.

    For a projection of actual IR, require a source-specific DMA assumption.
    No transfer to another opcode, scope, or a truncated state set. Existing
    non-projected fixtures and reviewed model fields keep their own contracts.
    """
    item = contract['facts'].get('configuration_read_complete_on_issue_return')
    fields = known(item, contract)
    states = task['states']
    if not (isinstance(fields, list) and states and all(s['storage'] in fields for s in states)):
        return False
    if 'projection' not in program:
        return not str(contract['scope'].get('code_id')).startswith('projection:')
    source = program['projection']['source_program_digest']
    spaces = tuple(a['space'] for a in task['accesses'])
    expected = {('GMEM','LMEM'): {'state:GR32','state:TR9'},
                ('LMEM','GMEM'): {'state:TR8','state:GR32'}}.get(spaces)
    return (contract['kind'] == 'synthetic' and contract['scope'] == program['scope']
            and fields == ['state:GR32', 'state:TR8', 'state:TR9']
            and item.get('source') == [source, digest(program['scope']), task['operation']]
            and task['operation'] == 'tl.tpu.copy' and task['resource'] == 'tensor_dma'
            and [a['mode'] for a in task['accesses']] == [1,2]
            and len(states) == 2 and {s['storage'] for s in states} == expected
            and all(s['mode'] == 3 for s in states))
