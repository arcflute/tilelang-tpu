# M9: one model-only redundant tail wait

`rv_lowering_preview="model_wait_elision"` requires `rv_taskgraph="explain"`
and the existing exact model-build/source identities. It returns a separate,
quarantined candidate; ordinary `kernel_source`, default off and all previous
preview rules remain unchanged. No apply mode or board permission is added.

The scope is one single-core FP16 noalias Copy loop, with a complete static
two-dimensional tile and `N=1..8`. Original operation order, GMEM strides,
native per-lane addresses, layout, descriptors and ABI are retained. M8's
`rvt-model-loop-copy-v1` full-wait candidate is the control **C0**, not the normal
reference R. The new `rvt-model-loop-tail-elision-v1` candidate **C1** removes
only the wrapper wait after the final body store wait. Body load and store
waits remain, including the store wait needed before the next iteration reuses
the same LMEM and descriptors. There are no extra versions or in-flight tasks.

## Relative proof and limits

The producer consumes public events and emits a new plan. Native emission
consumes that plan and retains the loop; the producer never edits final C.
The independent checker rechecks C0, compares final per-task completion,
source/target/configuration release and device-visibility states, retains the
same unknown effects and host obligations, and reconstructs dynamic execution
from actual C. It permits exactly the located wrapper-call difference, with
no other source change. The native sidecar alone is not proof.

This is a **conditional relative model proof**, not unconditional wait purity.
The reviewed model wait has temporary allocation, engine waits, thread cleanup
and a further model wait scope. Under initialized, defined normal execution,
no new work or external mutation between waits, and a successfully returned
first wait, the repeated wait adds no tensor/configuration/command-completion
or pending-thread obligation. Allocation statistics, interposition, injected
faults and general runtime-failure equivalence are explicitly outside the
observation domain. If the application needs those observations, this rule
does not establish equivalence. These restrictions are part of the canonical
reviewed semantics, not caller-supplied `proven=True` labels.

The finite supported C format must establish that the preceding wait is
unconditional and the tail contains no extra command, configuration update,
counter operation or unknown call. Zero-trip/dynamic/conditional loops and
other operations are not covered. A changed scope, implementation identity,
wait right, code, plan, native binding or handoff invalidates the check.

Whole-kernel validation remains **UNKNOWN** and host handoff remains
**UNPROVEN**. Equality of those verdicts is not the proof: the checker compares
the modeled state and unresolved obligations individually. Host event/readback
and cleanup remain separate. Model tag handling does not authorize any board
tag or synchronization change.

## Evidence and artifact identities

C0's output context cannot reuse an evidence bundle collected for its input
code. The actual lowering path recollects and admits C0 evidence, then binds
C1's output identity and recollects its evidence. Implementation basis, reference
code, control code, output code and rule identities are distinct. The output
context contains no hash of its own evidence/certificate, avoiding a cycle.

Candidate compilation remains behind an exact private-build permit and guard.
A separately authorized C0/C1 experiment has an immutable batch matrix and
whole-entry budget; it cannot reuse R/C permissions, promote kernel UNKNOWN,
enable board execution, or reset a previous batch. JSON persistence compares
canonical content, while modified authorization values still invalidate it.
No model runner, library, private source or raw experimental data is published.

## Validation

The CPU-only integration test uses real IR/codegen for N=1,2,5,8, verifies all
nine diagnostic/default modes produce byte-identical ordinary C, and checks
actual-C mutations after refreshing code fingerprints. Dynamic waits change
from `2*N+1` to `2*N`; the two body sites remain in the actual loop. Tests reject
missing/moved waits, changed addresses/configurations, wrong coverage, zero-trip
or unsupported control, stale evidence, removed host handoff and mismatched
model bindings. Pure tests cover budget persistence, domains and partial facts.

Limited isolated model observations were performed with explicit private
admission. They do not prove runtime-failure equivalence, physical overlap,
hardware synchronization or acceleration. No timing feeds a cost model.
Further transformations require their own dependency, effects, reuse and
completion proofs; this rule does not enable pipelining or wait merging.
