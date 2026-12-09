# Copy configuration across a retained data wait

`lower(..., rv_taskgraph="explain", rv_config_hoist_preview="obligations")`
adds an opt-in analysis for finite noalias FP16 Copy pairs. Supply the reviewed
model identity explicitly. The option defaults to `off` and has no application,
SDK compilation, model authorization or hardware execution mode.

This batch implements the **blocked-lowering outcome**. It generates and checks
an event proposal from real IR, but returns `candidate_source: null` and never
invokes a new native emitter. The normal source and previous candidate rules
remain unchanged. A positive synthetic proof does not admit real lowering.

## Exact edit and separate rights

For each iteration, the only proposed edit is:

```text
control: configure(load), issue(load), wait(load), configure(store), issue(store), wait(store)
proposal: configure(load), issue(load), configure(store), wait(load), issue(store), wait(store)
```

The control is the full-wait M8 plan. The wrapper wait remains; the M9 wrapper
elision is not composed with this proposal. The finite scope is one static loop,
N=1..8, one core, full two-dimensional FP16 tiles and original native storage.
Issue order, every issue-relative data wait, bindings, versions, addresses,
strides, lane setup, wait parameters and final consumers are invariant.
The planned maximum in-flight count stays one, and dynamic waits stay `2N+1`.

The M10 model provider supports consumption of the named configuration fields
on normal Copy issue return. It does not release tensor data. The new version
`rv-copy-config-hoist-analysis-v1` separately considers configuration writes,
primary and auxiliary wait accesses, ownership and dependency metadata.
Direct descriptor writes and the primary counter wait have a bounded disjoint
footprint in the reviewed model. The complete auxiliary wait footprint,
configuration ownership across that wait and associated automatic-dependency
state preservation remain unknown. Unchanged issue order alone does not prove
the latter. No auxiliary-idle precondition is invented.

The existing normal-execution observation scope remains conditional: exact
model build and enabled mode, initialized/open state, one core, no external
submitter/configuration writer and normal return without interposition. The
analysis does not extend to arbitrary failures, allocator observations or board
semantics. No runtime condition was observed by this offline batch.

## Independent checks

`rv_config_hoist.propose_config_hoist` only edits events. The separate checker
never calls it to decide legality. It independently enforces the finite edit,
register reaching definitions, iteration identity and unchanged non-event
bindings. It reuses the established prefix verifier while retaining the old
`serial_original_storage` rule. No earlier issue is authorized by a completed
configuration read.

Final reservations, logical value flow, per-field unknowns and host outputs are
compared explicitly. Equality of two UNKNOWN status labels is not a proof.
INVALID dominates missing facts. A frozen result fingerprints all nine inputs,
including program, both plans, contract, context, evidence, basis and actual
control package; any mutation requires a new check.

The bounded actual-C observer follows real metadata and TR/GR definitions at
each issue. It rejects extra statements, changed addresses/strides/dtypes,
wrong registers, undefined metadata and reads before the native stride helper
has supplied its value. Wrapper text, loop scope, lane setup and issue-relative
wait positions remain checked. The C0 control must first pass the existing
IR/native-address checker. This observer is structural and grants no admission;
it is not a new emitter or a general C parser.

## Results and limits

Real Copy N=1,2,5,8 produces an UNKNOWN local result with precise unresolved
commutation obligations; the whole kernel remains UNKNOWN and host handoff
UNPROVEN. The two-live-local case remains in the M10 diagnostic domain and is
outside this narrower proposal scope. Unsupported IR and analysis exceptions
preserve ordinary C.

Explicit synthetic contracts exercise passing and conflicting exchanges. A tiny
independent atomic-completion interpreter covers completion before configuration
and completion at the retained wait, with and without snapshot capture and a
configuration-observing wait. It is not a model of the SDK or physical engines.
Rehashed actual-C counterexamples are rejected for semantics, not merely a stale
digest. No hoisted native candidate, SDK build, model run or performance result
is claimed.

Before native lowering can be added, close the auxiliary/configuration and
dependency-metadata noninterference obligations under the existing scope, or
introduce and independently prove a separately versioned narrower scope.
Then split native Copy configuration from issue emission and independently
validate metadata lifetime and actual emitted configuration uses. Ordinary C,
all retained waits and execution denial must remain intact throughout.
