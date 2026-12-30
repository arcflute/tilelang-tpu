# RV task graph project: M0–M9

This project targets the BM1690E / SG2260E RV programming model. M1 provides
**analysis infrastructure only**. M2 adds finite contract-relative plan checking
([design and limits](M2_CONTRACTS_AND_PLANS.md)). It does not pipeline, reorder instructions,
remove synchronization, allocate versions or infer trusted costs/concurrency.
Chip name equivalence does not equate SDK versions or runtime backends.

The baseline is exactly `77401cb6f767c3d7dd3ca25510ff9b0cc67b8c1e` from
[TongmingLAIC/tilelang-tpu](https://github.com/TongmingLAIC/tilelang-tpu/tree/77401cb6f767c3d7dd3ca25510ff9b0cc67b8c1e).
The separate experimental conservative synchronization patch is **not** included.
No historical hardware/model result is attributed to this checkout.

## Explain interface

```python
artifact = lower(func, target="tpu -mcpu=bm1690e -tpu-programming-model=rv",
                 runtime_only=True, rv_taskgraph="explain")
print(artifact.rv_analysis["summary"])
```

`rv_taskgraph="off"` is the default and returns no sidecar. `explain` observes
the same lowering and native address assignment and invokes codegen once.
The returned C follows the original path; this API does not execute it.
`runtime_only=True` here skips parameter conversion, not a device launch option.
Use the compiler-only test bootstrap below for an environment without runtime
imports. The ordinary package's convenience imports are not audited by M1.

* `lower.py` snapshots input, before-address and after-address IR.
* `codegen_tpu.cc` records the actual native allocation and semantic-call C
  fragment; `codegen_rv.cc` records descriptor construction at emission.
* `rt_mod_tpu.cc` returns source and events from the same codegen instance.
  There is no global callback, second compilation or injected C annotation.
* `tpu_rv_effects.py` joins structurally identical calls across address
  assignment and checks static emission IDs/operation names. It extracts
  configuration calls from the captured emission, not an opcode/register table.
* `taskgraph.py` constructs logical, physical and configuration constraints.
  It imports no backend/runtime. Verification checks identity, effects and the
  complete required closure, including unchanged iteration distance vectors.
  This is an explanation consistency check, not independent plan admission.
* M2 adds `rv_contracts.py`, `rv_lifecycle.py` and `rv_plan_verify.py` for
  scoped facts, finite event/ownership plans and independent cell/event checking.

Static origin IDs are assigned to canonical semantic calls **before address
assignment**, after target legalization/optimization. Frontend input IR is
retained separately; a missing source span stays unknown. No claim is made of
stable IDs across arbitrary future optimizing transformations.

## Graph meaning and limits

Supported effects: FP16 GMEM-to-LMEM Copy, local Add and LMEM-to-GMEM Copy.
Rectangular logical regions are distinct from native **per-lane** allocation
envelopes. The latter retain alignment, padding inclusion, lanes, bank geometry
and original allocation/version identity. Overlapping envelopes are conservative;
they do not prove bank contention or flatten lanes into one address space.
Global arguments may alias unless the actual IR supplies `tir.noalias`.
Views with nonzero/unknown element offsets, explicit strides or inconsistent
layouts for the same data variable use unknown regions rather than falsely
comparable rectangles. Edges are conservative hazard closure, not exact reaching
definitions; intervening writes may make some edges redundant.

Graphs distinguish RAW/WAR/WAW, numerical order, logical alias relations,
physical reuse and descriptor/configuration reuse. Sharing read-only data does
not create a write hazard. Caller-provided completion annotations do not discharge graph constraints.
M2 separately checks scoped release and visibility rights; observing a sync
emission alone does not prove a blocking C-call or visibility contract. Waiting
cannot erase unknown semantics or original numerical/data dependencies. The compiler lifecycle's existing
initialization, lane-mask configuration and final sync request are recorded.

Finite static loops of at most eight iterations are expanded within a total
128-instance analysis budget. Exact instance distance vectors are preserved,
including distances greater than one. Dynamic/larger loops and unhandled effects
are conservative, not evidence of independence. Analysis-budget exhaustion or
identity mismatch returns `analysis_failed`, never an empty independence proof.
The supported numerical operation order and rounding are not changed.

SDK internal scratch/effects, descriptor capture, CSR ownership and completion
visibility remain global unknown obligations. A resource name denotes an
instruction class, not an independent hardware engine. All graphs are partial
explanations, not legality certificates or scheduling permissions.

## Reuse and next milestone

The MIT `Access`/`Task`/`Edge` vocabulary, RAW/WAR/WAW closure and graph-validation
principle are adapted from the earlier generic TileLang workload scheduler;
copyright/license headers are retained. A small adapter was chosen because its
phase planner assumes backend completion contracts and its allocation model is
linear. That planner, cost model, poll/parallel mapping, buffer version planner
and TPU-Kernel lowering are **not** migrated.

M2 defines scoped capability/complete/reuse/visibility facts, lexical and
asynchronous lifetime, and independent finite plan checking. Real completion
contracts remain unadmitted; synthetic test assumptions cannot enable real RV
execution. Original-order real plans are UNKNOWN, while deliberate known RAW
violations are INVALID. Unknown effects must retain serial fallback. Candidate scheduling,
early descriptor reuse, synchronization removal and trusted costs remain off.

## M3 bounded preview

[M3 design](M3_PROPOSALS.md) records the M2 capacity correction, independent
local-version renaming checks and two bounded structural proposal policies.
`rv_plan_preview="bounded"` is opt-in and compiler-only; default `"off"` preserves
codegen. It does not apply plans or change synchronization. Real contract/resource
gaps remain UNKNOWN; explicit synthetic projections are separate test models.
Original dependency evidence remains intact even when a local storage WAR/WAW
receives an independent version/lifetime proof.

## M4 asynchronous offline preview

`rv_plan_preview="async_bounded"` adds dependency/resource waits and multiple
in-flight tasks under explicit contracts. M3 `bounded` remains the full-wait
control; all modes remain compiler-only and default off. The real target keeps
unknown contracts and cannot apply these proposals. See [M4 design and limits](M4_ASYNC_PROPOSALS.md)
for command credits, wait granularity, configuration controls and independent
completion-order enumeration. No RV instruction, synchronization, hardware cost
or device behavior is changed.

## M5 non-executable backend mapping description

`rv_mapping_preview="describe"` requires `rv_taskgraph="explain"` and defaults
to off. Scoped evidence admission, immutable event descriptions and an independent
mapping checker now connect plans to the actual final Copy/Add C and native
allocation/configuration observations. Real structure can match while semantic
admission remains UNKNOWN; no real guarantee provider or executable mapping is
enabled. See [M5 design and limits](M5_EVIDENCE_AND_MAPPING.md). Synthetic mapping
tests consume automatically proposed M4 plans and retain separate host/device
visibility and reuse rights. All five diagnostic modes preserve C byte-for-byte.

## M6 serial lowering prototype

`rv_lowering_preview="draft"` is opt-in and returns a separate, unadmitted
Copy-only text artifact with unbound wait parameters and an unconditional compile
rejection. The public plan drives native addressed-IR emission; an independent
checker inspects the actual candidate C. Default full-chain validation still
requires host visibility; an explicit kernel context exports bound host
obligations without hiding pending kernel uses. Normal C remains byte-identical
in all diagnostic modes. See [M6 scope and boundary](M6_SERIAL_LOWERING.md).
No real guarantee provider, executable candidate, SDK build or device entry is
enabled by this prototype.

## M7 serial Copy model text

The opt-in `rv_lowering_preview="model_text"` binds a separate model-only rule
against exact reviewed build identities. Public events drive native emission;
an independent checker inspects the resulting C. Default C and the original
unbound draft remain unchanged. Compilation, isolated experiment admission,
kernel semantics and host obligations are separate decisions. See
[M7 design and limits](M7_MODEL_BINDING.md). No hardware or concurrency mode is enabled.

## M8 finite serial model Copy loops

`rv_lowering_preview="model_loop"` retains a static loop with `N=1..8`, original
native addresses and full waits after each Copy. Iteration-specific public
events feed native emission and an independent actual-C/lifetime check. Exact
partial model contracts and separate R/C experiment admission do not establish
board or full-chain validity. Normal C remains unchanged. See
[M8 design and limits](M8_LOOP_MODEL.md); no concurrent pipeline is enabled.

## M9 relative model tail-wait elimination

`rv_lowering_preview="model_wait_elision"` produces a separate model-only
candidate from public events. A conditional relative proof and independent
actual-C check permit removing only the duplicate wrapper wait after the final
body store wait. The original complete-wait candidate remains the control and
fallback; ordinary C stays unchanged. Full kernel and host validity remain
unclosed. See [M9 proof scope and limits](M9_WAIT_ELISION.md), including the
explicit exclusions for runtime-failure and allocator-observation equivalence.

## M10 body-wait obligations

`rv_body_wait_analysis="obligations"` adds an explicitly non-executable analysis
of wait deletion/delay and early configuration. It checks actual Copy IR/C and
native allocations with a separate, partial model issue-field provider and the
independent prefix verifier. Config field read completion, source release,
visibility and command credit remain separate. All default and existing
candidate C stays unchanged; no body-wait transformation is applied. See
[M10 obligations and limits](M10_BODY_WAIT_OBLIGATIONS.md).

## M11 configuration/wait commutation analysis

`rv_config_hoist_preview="obligations"` proposes moving same-iteration store
configuration across a retained load wait, then independently checks definitions,
prefix lifetimes and unchanged exit obligations. Real Copy N=1,2,5,8 remains
UNKNOWN because the complete wait/configuration exchange is not established.
No new native candidate is emitted. The full-wait control, normal source and
M9 rule are unchanged. See [M11 evidence boundary and checks](M11_CONFIG_WAIT_COMMUTATION.md).

M12 refines these UNKNOWN results with object ownership and dependency-state
obligations, without granting additional facts or emitting a hoisted native
candidate. See [M12 state ownership boundary](M12_STATE_OWNERSHIP.md).

M13 binds more of the scalar entry, constructor-selected dispatch and memory
ownership chain. The remaining bootstrap/registration boundary still blocks
native hoisting; existing facts and output rules are unchanged. See
[M13 entry and dynamic-dispatch boundary](M13_ENTRY_BINDING.md).

M14 binds the selected model runtime/daemon bootstrap and worker-core branch,
while retaining the registration and lifetime proof boundary. No hoisted native
candidate is enabled. See [M14 bootstrap review](M14_BOOTSTRAP_BOUNDARY.md).

## M15 exchange-window registered state

[M15 review](M15_SWAP_WINDOW.md) distinguishes completed registration calls,
retained storage decorators and actual wait/worker observers. Conditional vector
writes are not pure reads. A remaining auxiliary-work footprint obligation keeps
configuration hoist unadmitted (H=0); no old provider or native path is widened.

M16 separates configuration initialization from engine queue/completion state
and adds entry-claim and pending-work counterexamples. The real entry invariant
remains unclosed, so no native H is emitted. See
[M16 entry state and pending work](M16_ENTRY_PENDING_WORK.md).

M17 separates message replies, launch control work and kernel-start polling,
and checks actual-C wait prefixes against sealed output baselines. The remaining
entry producer/command-period proof is explicit; H remains disabled. See
[M17 poll coverage](M17_POLL_COVERAGE.md).

M18 connects finite guard, producer, wait and reset relationships while keeping
the selected prefix's storage-context effects unresolved. The conditional
composition check does not admit a real entry; H remains absent. See
[M18 entry composition](M18_ENTRY_COMPOSITION.md).

M19 repairs a private submission-order composition check and separates command
checking, storage and actual queue submission. Registered destination binding
still prevents real hoisting admission; production providers and native code
remain unchanged. See [M19 storage and submission](M19_STORAGE_AND_SUBMISSION.md).

M20 separates an owned registration slot from its borrowed destination and
reviews which pipeline work actually depends on configuration hoisting. H remains
unadmitted; the recommended next unit connects existing proposals and mapping to
real native constraints without applying a concurrent schedule. See
[M20 registered objects and route](M20_REGISTERED_OBJECTS_AND_ROUTE.md).

M21 connects each bounded asynchronous proposal to the existing independent
plan/mapping checks and reports its differences from actual IR/native/C bindings.
The original mapping result and ordinary C remain unchanged. Synthetic
exploration stays separate from real semantics; no schedule is applied. See
[M21 candidate mapping integration](M21_CANDIDATE_MAPPING.md).

M22 connects candidate slots to actual allocation/use selectors and precise
finite Copy definitions and consumers. M23 consumes that interface in an
explicit offline Shadow IR, re-runs native allocation with checked conservative
reservation where needed, and independently observes native C. Original order
and ordinary output remain unchanged; no asynchronous schedule or H is applied.
See [M22 requests](M22_STORAGE_REQUIREMENTS.md) and
[M23 shadow storage](M23_SHADOW_STORAGE.md).

M24 adds an explicit [Shadow event consumer](M24_SHADOW_EVENTS.md): existing
public configure/issue/wait plans now reach reordered, source-bound TIR and a
separate native text outlet. Abstract waits remain unbound to SDK semantics;
ordinary code and real admission are unchanged.

M25 adds [conditional model wait binding](M25_CONDITIONAL_WAIT.md) beside the
UNBOUND outlet. The guarded native text uses a reviewed model API branch;
runtime conditions, real plan admission and host obligations remain UNKNOWN.
No synthetic rights enter the real provider and no execution permit is created.

M26 adds a [finite counter-period diagnostic](M26_COUNTER_PERIOD.md) for the
fixed first-N2 question. Submission targets, completion bases, threshold
sampling and reset control publication are checked separately. The entry
relation remains UNKNOWN; synthetic traces grant no real permissions.

[M27–M29 mixed Shadow preview](M27_M29_MIXED_SHADOW.md) covers explicit
Copy/Add projections, bounded group selection and checked native placement
feedback. Waits remain abstract and all mixed artifacts are non-executable.

[M30–M32 stage checks](M30_M32_STAGED_SHADOW.md) documents native assignment
replay, the opt-in mixed Copy/Add phase oracle, class limits and adaptive search.

[M33–M35 descriptor lifetimes](M33_M35_DESCRIPTOR_SHADOW.md) covers directed
lease failures, conservative synthetic configuration allocation and the
guarded V2 mixed Shadow observer.

[M36–M38 physical leases and address feedback](M36_M38_ADDRESS_FEEDBACK.md)
describes generation checks, conditional dependency fields and bounded
native replays on one fixed mixed plan.

[M39–M41 execution dependencies](M39_M41_EXECUTION.md) follows independent
issue samples through conditional read gates and checked layout selection.

[M42–M44 verified decisions and local snapshots](M42_M44_LOCAL_SCOPES.md)
covers input integrity, budget-aware shortlisting and independently checked
synthetic control scopes on fixed Shadow plans.

[M45–M47 mixed prefixes and native control observations](M45_M47_NATIVE_SCOPES.md)
covers conditional wait obligations, capped address domains and the guarded
native V3 observer.

[M48–M50 serial load comparison](M48_M50_LOAD_REFERENCE.md) covers request
binding, per-value address equalities and read-only instance association.

[M51–M53 ordered comparisons](M51_M53_ORDER.md) covers the control-free
request, guarded source reference, serial order and one preconfigured pair.

[M54–M56 serial descriptor comparison](M54_M56_DESCRIPTOR.md) separates
the first prefetch's register assignment from its issue and wait positions.
The new native description requires an explicit synthetic request.

[M57–M59 source order on a fixed layout](M57_M59_LAYOUT.md) covers
serial address replay, complete task comparisons and offline checks.

[M60–M62 serial object inspection](M60_M62_SERIAL_OBJECTS.md) covers
two native serial descriptions, static call verification and offline
checks for typed host observations.

[M63–M65 serial model test sources](M63_M65_SERIAL_MODEL.md) describes
the dedicated paired output, a live-slot counterexample and separate
numerical and diagnostic checks.

[M66–M68 first-pair checks](M66_M68_FIRST_PAIR.md) describes the strict
diagnostic boundary, the serial descriptor control and two object-only
comparisons on the same assigned role layout.

[M69–M71 pair subsets](M69_M71_PAIR_SUBSETS.md) describes the opt-in
late configuration policy, post-allocation checks and synthetic limits
for keeping or splitting independent pairs.

[Hierarchical RV experiments](hierarchical_study.md) covers work-item ownership,
independent storage, finite reduction pipelines and typed frame validation.

See [Scan reductions and panel waves](scan_panels.md) for the experimental
operand verifier, explicit partial sums, rectangular outputs and cost checks.

## Rank-local panel iterations

See [Rank-local N iteration schedules](cross_iteration.md) for the bounded
inter-iteration graph, packed storage, native lowering and operand checks.

[Physical panel events](physical_panel_events.md) describes rectangle
dependencies, body drains and the optional extra weight placement rule.

[Weight storage and descriptor lifetimes](resource_binding.md) describes
independent resource choices, native replay and validation of grouped
and staggered panel plans.

[Finite engine windows](engine_timeline.md) covers preparation, carried matrix results, split reductions and conditional resource estimates.

[Scheduling with finite queues](queue_scheduling.md) covers opt-in issue windows, controlled preparation and post-allocation checks.

[Panel granularity](granularity.md) explains resident rows, independently sized writebacks and incremental preparation.
