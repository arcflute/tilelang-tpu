# Finite serial Copy loops and model-only completion

M8 extends the public-event lowering to one static serial loop with `N=1..8`.
It retains one core, FP16, explicit noalias, a complete two-dimensional tile,
original operation order, native LMEM allocation, descriptor numbers and wrapper
ABI. This is serial lowering, not cross-iteration software pipelining.

## Compiler path

`lower(..., rv_taskgraph="explain", rv_lowering_preview="model_loop", ...)`
returns a separate `BOUND_MODEL_LOOP_TEXT` sidecar. It requires exact reviewed
model build identities and remains default off. `kernel_source` is the normal
reference C, including on an unsupported input or analysis failure. The older
`draft` and `model_text` rules retain their meanings and restrictions.

`rv_loop_lowering` consumes finite task instances, original operand/version
bindings and native coordinates. Each instance contributes configure, issue and
global-wait events; a separate wrapper wait drains the kernel. For `N` iterations
there are `2N` tasks and `6N+1` public events. Native addressed-IR emission keeps
the original loop, with a wait after both static Copy calls. It does not duplicate
finished C strings or change offsets. The generated global stride uses the full
tensor width `N*tile_width`, while each Copy operates on one tile.

`rv_loop_check` independently reconstructs the dynamic trace from actual C loop
bounds, call/configuration positions and operands. It checks exact original
per-lane geometry, bindings, wait coverage and parameters, and wrapper structure.
Only the inspected wait lines and private-build guard may differ from reference
C. Extra statements, unsupported formatting and unaccounted preprocessing do not
receive a structure match. Hashes establish identity, not semantic correctness.

## Cross-iteration lifetime

Logical allocation instances retain their iteration and lexical origin even
when they reuse the same native LMEM address. The plan checker compares access
regions across instances only when their original TIR allocation identity and
every supported native coordinate/layout dimension agree. It does not flatten
arbitrary lane/bank envelopes into exact byte occupancy.

Each load completes before its consumer and descriptor reconfiguration. Each
store completes before the next iteration may overwrite the local source.
Removing the store wait produces a concrete source-overwrite violation under
the model contract. Completion does not erase unknown effects or the need for
future consumers. Maximum outstanding demand is one by this serial plan and its
conditional completion proof; this does not assert a hardware queue capacity.

## Partial model evidence

`rv_model_contracts` admits only exact fields of a reviewed, immutable-by-value
Copy provider. It binds the model build set, program digest, RV target, model
mode and explicit execution conditions. The caller must independently establish
those conditions before an experiment. The provider supports conditional
execution completion, source/target/configuration reuse and visibility to later
model consumers. It does **not** grant complete operation effects, host visibility,
capture at issue, physical resource overlap, queue depth or board guarantees.

The provider's completion basis is implementation review, not a numerical pass.
`effects_complete` remains unknown, so the general kernel verdict and full host
chain remain UNKNOWN. An explicit bounded model experiment can still be admitted
when structural checks pass and no definite INVALID exists. Its event wait,
readback and output checks establish observations for that run only.

## Separate reference/candidate admission

`rv_model_experiment` distinguishes normal-reference provenance from independently
checked public-event candidates. R must match `MATCHED_NORMAL_REFERENCE`; C must
match `MATCHED_BOUND_MODEL_LOOP_TEXT`. Neither role can borrow the other role's
inspection. Code, compiler, model, harness, input, rules and isolation identities
bind each permission. Actual input/output allocations must also be disjoint.

`ModelBatchBudget` is independently supplied operator context, not a candidate
field or a security credential. The private runner owns authorization and a
persistent, complete-entry reservation. Matrix order, role, compiled shape,
recipe and consistent entry/kernel/unit counters are checked. Unknown entry
recipes, stale identities and insufficient balances reject before SDK loading.
The old M7 admission retains its original limit. No public API launches a model
or device, and ordinary executable-source selection remains closed.

## Validation and limits

The CPU integration test covers `N=1/2/5/8`, both pilot tile widths, full-tensor
strides, actual-C mutations, plan/lifetime violations, provider identities,
R/C admission, unsupported inputs and failure fallback. It compares all eight
diagnostic modes and saved starting-point C byte-for-byte, without normalization.
The older single-tile rule has its own regression. Runtime evidence and SDK
materials are private; they are not portable permissions attached to this commit.

Unsupported: dynamic or nested loops, tail tiles, aliasing, extra operations,
address/version changes, early configuration, multiple in-flight tasks and wait
removal. Model observations establish neither board synchronization nor performance.
Any future wait merging or buffering requires a new event plan, renewed lifecycle
and actual-code checks, explicit applicable contracts and separate execution
authorization. This milestone enables none of those transformations.
