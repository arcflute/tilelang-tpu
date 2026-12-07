# M2 correction and M3: version renaming and bounded plan previews

M3 produces **offline plan objects only**. It does not apply them to TIR/C,
change the native allocator or synchronization, estimate hardware speedups,
execute kernels, or enable production scheduling. Default codegen is unchanged.

## Corrected resource trust boundary

The M2 checker accepted a candidate that moved a 64-byte allocation from address
0 to 128 while changing its original `capacity_per_lane=64` to 256. That was a
validation defect. Native geometry/resource assertions are now checked against
original objects and an independently supplied `context["resources"]`, never
against a candidate's self-declared increased limit.

`rv_resources.py` distinguishes:

* capacity: an address-space/model ceiling, with scope and evidence basis;
* budget: simultaneously live native reservation bytes **per lane**;
* reserved intervals: excluded addresses in the same coordinate system;
* two-version limits per object and two addresses per known input-allocation
  family, as restrictions of this finite analysis implementation.

The context binds the original program digest and target/SDK/code/mode scope.
Candidate capacity deletion/increase, inconsistent original capacities,
relaxed context ceilings, reserved-address use, changed geometry and excess
versions are rejected. Missing bounds remain unknown; candidate fields cannot
supply the missing evidence. Real compiler model constants are not physical-board
capacity measurements. A task allocation budget is not the hardware capacity.

Budget accounting includes both in-flight reservations and defined values with
future consumers. A full wait does not erase an unconsumed value. The checker
unions occupied native intervals per lane, retaining layout/bank comparability;
it does not add all historical allocations. Sequential reuse can therefore fit
a one-value budget. Incompatible layouts and uncertain completion produce
obligations, not a false definite over-budget violation. Structural metrics mark
incomplete liveness reasoning separately.

## Value preservation versus storage order

The original program, task identities, dependency records and distance vectors
remain unchanged. The verifier independently reconstructs original per-cell
reaching values and checks that every candidate read obtains that exact value.
GMEM interface versions and externally observable write order remain fixed.
RAW, recurrence and explicit numerical-order constraints remain mandatory.
M3 conservatively retains historical RAW edges even where some are redundant;
it is not a maximally permissive value optimizer.

A reversed **local WAR/WAW** may proceed to a version-renaming check when the
conflicting accesses bind to distinct versions. This is not enough to pass:
the independent event interpreter still checks the original value read, native
address overlap, retained live values, in-flight access, waits, configuration
and resource bounds. A proposal's `renaming_notes` grants no permission.
The result exposes `renaming_checks` as `PROVEN_UNDER_CONTRACT`, `UNRESOLVED`,
or `REJECTED`; overall INVALID still dominates unknowns.

Example, with explicit synthetic waits and sufficient independent resources:

```text
original:  w0(x) -> r0(x) -> w1(x) -> r1(x)
bindings:  w0/r0 = x/v0 @ 0; w1/r1 = x/v1 @ 128
candidate: w0 -> w1 -> r0 -> r1
```

This passes under the synthetic contract while preserving the original audit
WAR record. Wrong reader bindings or aliasing both versions to the same exact
address are rejected. Operation completion does not make the first value dead:
`r0` must still receive `w0`'s value. Real conservative address envelopes cannot
be upgraded to exact occupancy to obtain this proof; uncertainty remains UNKNOWN.

## Two structural policies

`rv_plan_proposals.propose_plans(program, contract, context, ...)` returns the
original-order control and at most two alternatives. It never asks the verifier
which next step to choose. Every complete proposal, including the control,
subsequently goes through `rv_plan_verify.verify_plan`.

| Policy | Deterministic priority | Tradeoff |
| --- | --- | --- |
| `ready_first` | Ready tasks preparing local inputs, then longest dependency-chain length, then original position | May retain two versions to prepare later inputs earlier |
| `memory_pressure` | Lowest post-wait live-value footprint, then issued footprint, then original position | Advances consumers and favors earlier reclamation |

Priority uses access structure, graph length and declared native geometry;
there are no operator-name templates, operation-time constants, engine-count
assumptions or measured costs. A one-step feasibility guard avoids selecting a
task that immediately leaves no feasible ready task. It shares the explicit
analysis-step budget, does not call the verifier, and is not a complete search.

The producer's value reasoning uses reverse whole-region coverage; partial or
multiple reaching writes are outside its scope. The checker uses independent
finite-cell histories and an asynchronous interpreter. The producer uses at most
two native slots per allocation family, chooses aligned addresses outside existing
slots/reserved intervals, and supplies explicit access/version bindings.
All produced alternatives conservatively request a full scoped wait after each
operation, covering source, target and configuration reuse. If the matching
contract does not grant these rights, independent verification remains UNKNOWN
or rejects the plan. No contract is relaxed during candidate generation.

Limits: 32 task instances, 64 accesses/states per task, two local slots,
1–3 returned candidates, 1–512 analysis steps per strategy (default 256).
The baseline consumes one candidate slot. A budget stop, unsupported structure
or missing resource context is reported explicitly with an unapplied original
fallback/reference; it is not evidence that no legal plan exists. A finite
structural proposal is not an optimal hardware schedule.

## Real preview and explicit synthetic projection

```python
artifact = lower(func,
    target="tpu -mcpu=bm1690e -tpu-programming-model=rv",
    runtime_only=True, rv_taskgraph="explain",
    rv_plan_preview="bounded",  # default is "off"
    rv_plan_preview_limits={"max_candidates": 3, "max_steps": 256})
preview = artifact.rv_analysis["plan_preview"]
```

The preview consumes the same actual lowering/allocation/emission result. It
never compiles again for a report or changes C. Invalid preview budgets and
preview failures leave generated C intact. Use the compiler-only bootstrap in
[WORKFLOW](WORKFLOW.md); the API never performs device execution.

Real lowering retains unknown SDK/capture/completion semantics and unknown
usable allocation budget/reserved regions. Consequently it returns the original
UNKNOWN plan and explicit blocked reasons for additional strategies. It does
not silently instantiate synthetic capabilities.

An offline test may **explicitly** call `synthetic_projection`. The projection
copies the source structure, records its digest/scope, records every added
assumption, and retains the original unchanged. It assumes complete declared
effects, disjoint external arguments, exact full-lane envelopes, full wait rights
and no reserved regions in a test address space. Capacity/budget are explicit
model parameters. Non-SDK unknown effects/control obligations remain unknown.
Results carry `synthetic_test`, cannot map to a real backend, and have no hardware
execution evidence. Projection results are reported separately from real results.

## Verification and observed structural comparison

Pure offline cases cover the capacity defect and related mutations, separated
WAR/WAW renaming, wrong versions/addresses, recurrence and GMEM order,
multi-consumer lifetime, configuration reuse, resource/context mutation, unknown
rights, bounded search and explicit projection. A hand scalar-memory oracle
checks all 24 orders of four tasks at both disjoint and aliased addresses; no
accepted plan may disagree with its read values. Producer independence is tested
with the checker replaced during generation, then the saved proposals are
independently checked. This does not replace real compiler integration.

Actual RV compilation covers Copy N=1, Add N=1, dependent Adds N=2 and Add N=5.
Off/explain/bounded-preview C is byte-identical without normalization, including
failure and invalid-budget fallback. For each structure, separately identified
synthetic projections compare all three policies at live budgets 192 and 384
bytes per lane. These are **test parameters**, not SG2260E capacity claims.
For Add N=5 at budget 384, ready-first reaches a model peak of 384 bytes per lane,
while original and memory-pressure remain at 192. All three retain 20 model
waits and at most one in-flight task. This demonstrates structural differences,
not hardware overlap, latency reduction or a selected production winner.

Before actual RV lowering of a proposed plan, the project still needs reviewed,
version-matched completion/capture/visibility and resource ownership evidence,
a backend event mapping, sufficient physical-access precision, and independent
validation at that boundary. Historical device entries stay closed; M3 introduces
no runtime path, new trusted costs, sync removal, hardware experiment or PR.
