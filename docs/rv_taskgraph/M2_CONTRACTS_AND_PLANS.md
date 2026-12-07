# M2: scoped contracts and finite plan checking

M2 adds **compiler-only analysis objects** and an independent verifier. Plans
are never applied to TIR or generated C. No search, candidate lowering,
synchronization edits, address allocation, profitability or device execution
is enabled. The project remains infrastructure work.

## Interfaces and result meaning

`lower(..., rv_taskgraph="off")` remains the default. `explain` now includes
`lifecycle`, `plan`, `capability_contract`, `verification_context`,
`plan_validation` and `lexical_allocation_stages` in the existing sidecar.
They describe the actual lowering, native allocation and captured codegen;
no second compilation is performed to produce the explanation.

An offline caller can copy that explicit plan, edit its analysis events and
call the independent checker:

```python
from copy import deepcopy
from tilelang.engine.rv_plan_verify import verify_plan

analysis = artifact.rv_analysis
candidate = deepcopy(analysis["plan"])
result = verify_plan(analysis["lifecycle"], candidate,
                     analysis["capability_contract"],
                     analysis["verification_context"])
print(result.as_dict()["status"])
assert result.is_current(analysis["lifecycle"], candidate,
                         analysis["capability_contract"],
                         analysis["verification_context"])
```

Use the audited compiler-only bootstrap described in [WORKFLOW](WORKFLOW.md).
Ordinary package convenience imports are outside that bootstrap's guarantees.

| Result | Meaning |
| --- | --- |
| `INVALID` | A concrete input/semantic/contract-relative violation with operations, object/state, iterations and IR source. It takes precedence over other unknowns. |
| `UNKNOWN` | Required facts are missing, a region/control construct is unsupported, or a finite analysis budget is exceeded. This is not an error in the original program. |
| `VALID_UNDER_CONTRACT` | The finite plan passes under the explicitly bound assumptions. It is not hardware execution evidence or permission to enable scheduling. |

Original issue order preservation, backend mapping and hardware execution
evidence are separate fields. Missing performance costs never make a plan
semantically invalid. `ValidationResult` holds an immutable JSON snapshot and
four fingerprints (program, plan, contract, context); input changes invalidate
`is_current`. It is an analysis result, not a security credential or runtime
admission token. Editing a dictionary returned by `as_dict()` does not edit the
stored result.

## Contracts: distinct rights, exact scope

`rv_contracts.py` binds target, programming model, SDK identity, generated-code
identity and runtime mode. Evidence labels are `EVIDENCE_SUPPORTED`,
`LIMITED_OBSERVATION`, `SYNTHETIC`, or `UNKNOWN`. Labels and caller-filled strings
are not proof. Instruction classes and the mapping to physical resources are
separate; different APIs do not imply separate engines.

Contracts separately describe complete operation effects, instruction class,
issue ordering, capture at issue, wait coverage and these wait results:

* execution complete;
* source reusable;
* target reusable;
* target visible to device and/or host;
* configuration reusable.

Completion alone implies none of the other four rights. Capture of a descriptor
does not imply operation completion. Every consumer must release its own source
reservation before a shared value can be reclaimed. A wait covers explicit
previously issued task IDs in an allowed instruction class; future IDs and a
class mismatch are rejected. This is a finite model of coverage, not a claim
about a particular hardware tag implementation.

**No real completion/capture contract is admitted in M2.** Actual IR/emitted C
observations remain scoped observations; SDK identity is unknown in compiler-only
lowering. A future reviewed, version-matched evidence provider is required before
real completion facts can be admitted. Filling `proven=True` or an evidence
string cannot bypass this boundary. Historical numerical passes and CModel
behavior are not imported into contracts.

Synthetic contracts require `domain="synthetic_test"`, a `synthetic:` target,
matching scope and `runtime_mode="synthetic"`. They describe hypothetical
asynchronous operations, submission-only order, declared finite-cell effects,
and explicit wait rights. They cannot be attached to a real RV context. Synthetic
success has backend mapping `NOT_APPLICABLE_SYNTHETIC` and hardware evidence false.

## Objects and in-flight lifetime

Input, before-address and after-address lexical scopes are recorded separately.
The adapter joins an input allocation to a lowered one only when the TIR data
Var identity uniquely survives; otherwise that link is unknown. Moving an
allocation during lowering does not retroactively change its input scope.

Lowered allocations inside an expanded loop receive different logical instance
IDs. Those objects can still reuse the same physical per-lane address. An
allocation outside a loop retains one object across iterations. Native identity,
address, bytes per lane, alignment, padding inclusion, lane count and bank
geometry are retained. Lexical scope exit and last issue are not release proofs.

The producer reports conservative definition/consumer candidates (reads are
processed before writes, including an in-place Add whose output argument comes
first). The verifier independently reconstructs reaching definitions on bounded
finite cells. No numerical operation is fused or reordered in generated code.

Malformed nonempty native metadata is rejected before interval arithmetic:
non-integer/bool/negative addresses, nonpositive sizes, invalid alignment,
unpadded envelopes and exceeded known capacity. Missing metadata remains unknown.
A zero-trip program has no task instances; a zero-sized allocation is not used
to stand for a nonempty operation. Different layouts/lane/bank geometry are not
silently flattened. Distinct objects are compared in native address coordinates,
not unrelated tensor coordinates. Real overlapping per-lane envelopes are only
possible overlaps; exact full-envelope occupancy exists solely as an explicit
synthetic test assumption.

A plan binds each access to an explicit allocation version. Local versions may
be specified offline, with unchanged geometry and validated new addresses. M2
does not search for versions or allocate them. External GMEM interface versions
cannot be replaced. Configuration writes, reads/capture and operation completion
have distinct events/rights. Released versions cannot be used again.

## Independent checking path

```mermaid
flowchart LR
  IR[Actual IR and emission] --> P[Finite effects and object instances]
  P --> B[Pairwise dependency proposal and original event plan]
  P --> V[Independent cell histories and event interpreter]
  B --> V
  C[Scoped contract] --> V
  V --> R[INVALID / UNKNOWN / VALID_UNDER_CONTRACT]
```

`taskgraph.verify_graph` remains an explanation consistency check.
`rv_plan_verify` does not call it, `diagnose`, or the producer's dependency
routine. Its original-order cell histories reconstruct RAW/WAR/WAW and explicit
numerical-group constraints, retain exact iteration distance vectors, and detect
deleted/changed required dependencies. The candidate interpreter checks task and
source identity, reaching values/version bindings, in-flight source/target
conflicts, physical reuse, configuration versions, waits and releases. Unknown
scratch, writes and configuration semantics survive every wait.

The supported model is deliberately finite: at most 128 tasks, 1024 events,
512 objects/allocations, 64 accesses or states per task, 4096 cells per access and
65536 total enumerated cells. Regions use nonempty integer rectangles in one
object's coordinates. Dynamic views, possible aliases and unknown effects retain
proof obligations. Only finite serial/unrolled loops up to eight iterations per
loop are expanded by the adapter. Other loop kinds, uncertain Block predicates,
unproven Block bindings, reductions and unknown statement wrappers are explicitly
conservative. This is not a universal loop or general alias proof.

## Offline evidence and next boundary

The actual compiler cases are Copy, Add, two dependent Adds (N=2), and repeated
buffers/configuration (N=5). Their original plans preserve issue order and return
`UNKNOWN` for real target contracts. Deliberately reversing a known RAW returns
`INVALID`. Swapping two logically independent loads remains `UNKNOWN` because
actual emitted registers are reused without an admitted capture/release contract.
Off/explain C is byte-for-byte identical, with no normalization. A real Mul
outside scope stays unknown, and injected analysis failure preserves C.

Synthetic tests exercise both valid and invalid plans, independent reordering,
multi-consumer release, partial waits, capture versus completion, stale results,
wrong versions, geometry and identity errors. A six-permutation hand oracle
accepts exactly the three orders with producer before consumer. Monkeypatching
both the graph diagnosis and producer dependency routine to fail does not break
the independent verifier.

Before actual RV plan generation/lowering, obtain a reviewed backend contract
for the selected SDK/code/mode, define a supported event-to-backend mapping,
preserve independent validation, and verify configuration ownership and precise
physical access mappings where envelope reasoning is insufficient. A next
milestone may develop a **bounded offline proposal producer** under synthetic
contracts first. Real synchronization changes, early reuse, scheduling search,
trusted costs, automatic enablement and hardware execution remain outside M2.
