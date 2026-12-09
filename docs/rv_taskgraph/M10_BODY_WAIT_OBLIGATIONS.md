# Copy body-wait obligations

`lower(..., rv_taskgraph="explain", rv_body_wait_analysis="obligations")`
adds an opt-in, compiler-only analysis alongside ordinary C. Supply the exact
reviewed model build identity explicitly to obtain the partial model projection.
Missing identities or unsupported IR produce a diagnostic and retain ordinary C.
The option defaults to `off`; there is no apply mode, emitted concurrent kernel,
SDK build, model entry, hardware permission or cost update.

## Separate rights

The new `atomic-model-copy-issue-fields-v1` provider is separate from the M8
completion provider and M9 tail-wait proof. Its conditional implementation
deduction covers the explicitly represented TR/GR fields of finite, noalias,
FP16 full-tile Copy load/store instances. Successful issue return has consumed
those fields into an encoded command, whose bytes are copied into model-owned
storage. The command carries data addresses; it does not copy source data at
issue. Conditions include the exact model build, enabled execution, no command
dump, one core, initialized/open model state, no external submitter/configuration
writer, and normal return without interposition. These are conditional analysis
premises, not newly observed runtime conditions.

| Point or right | Treatment |
| --- | --- |
| TR/GR configuration write | Actual C observations identify definitions and uses. |
| Successful Copy issue return | Read completion of named TR/GR fields only. |
| Capture at instruction issue / all CSR capture | Remains unknown. |
| Source reusable / target write complete | Requires the separate completion facts; never follows from field copying. |
| Model consumer visibility | Separate completion/memory-order fact. |
| Queue credit, physical resource sharing | Unknown; queue backpressure code is not a capacity claim. |
| Host visibility and full-chain readiness | Separate unresolved handoff; never inferred from device visibility. |

Automatic dependency state, command storage/checking, error paths and unmodeled
SDK effects remain obligations. No full `effects_complete` guarantee is added.
The provider is marked analysis-only; all model experiment authorization routes
reject it. Board semantics remain unadmitted. The older providers and candidate
rules retain their meanings.

## Finite event checks

`rv_wait_constraints` proposes a full-wait control and finite wait/configuration
placement edits without deciding legality. `check_wait_change` uses the existing
independent cell/value/lifetime verifier on the complete candidate. It does not
call the edit producer to prove correctness. The control also runs through the
unchanged serial-original-storage verifier.

The new explicit analysis domain retains the original issue order, bindings,
versions, native geometry, dependencies/distances and final host consumers. It
does not remove the old serial guard. Configurations and waits may move only as
offline analysis objects; every event prefix is checked for reads, writes,
configuration ownership and resource reservations. Reaching values are checked
before reads, so a final drain cannot hide an earlier wrong read. Unknown effects
survive waits. Known violations take priority over unrelated unknowns.

The context binds the program, control, resource policy and actual C observation.
A candidate cannot edit allocations, reserved areas or command credit. This
provider admits no new real resource facts; even consistently rehashed assertions
of queue credit or reserved space are refused. A smaller task budget is a policy
constraint, not new hardware evidence. Result snapshots become stale after any
program/plan/contract/context/C/evidence change.

The actual-C observer independently relates calls, configurations and operand
coordinates to the real addressed IR. A per-lane envelope is not flattened into
tensor bytes. Different logical loop objects at the same native address remain
physical reuse; unrelated envelopes with insufficient coordinate information
remain conservative overlaps. Output includes event positions, sources,
iterations, values/addresses/configurations, missing rights and next requirements.

## Results and scope

Real compiler integration covers Copy N=1,2,5,8 and a four-Copy graph with two
simultaneously live local buffers. The native allocator gives the latter two
non-overlapping per-lane envelopes; the diagnostic retains their shared GR
configuration identity.

* Removing or delaying the load wait fails the consumer visibility obligation.
* Reusing the same LMEM for a subsequent load before the prior store releases it
  fails the source reservation obligation, including across loop instances.
* Early reuse of the represented configuration fields can be locally justified
  under the new model premises. That does not release data or admit another issue.
* Independent native storage removes that particular overlap, while implicit
  effects, reserved space/budget, command credit and wait effects remain unknown.
* All real complete-kernel results remain UNKNOWN or reject an unsafe finite
  candidate. No result diagnoses the unchanged original program as numerically
  wrong, and no body wait is removed from generated code.

The default preview uses a C0-style full-wait analysis control, including a
wrapper drain; it does not assert that ordinary C contains those body waits.
It shows edits at the first two body waits, not an exhaustive wait search. The
same checker also consumes the independently checked M9 C1 plan. C1 has no
wrapper rescue wait: deleting its final body store wait is rejected at N=1,2,5,8.
These control identities are kept distinct in the saved-artifact tests.

Explicit synthetic fixtures additionally establish a harmless two-outstanding
case and reject bad reads, configuration overwrites, physical aliasing and
incomplete consumer release. An independent atomic-completion oracle consumes
the proposed events, enumerates both completion orders and finds the read-first
counterexample when the producer wait is absent. It is bounded (1,000 states in
these tests), is not a CModel/hardware simulator, and reports budget exhaustion
as unverified.

`test_rv_body_wait_constraints.py` is standard-library only.
`test_rv_body_wait_integration.py` uses the guarded compiler-only CLI and saves
actual input/stage IR, C, native allocations and diagnoses outside Git. It
requires an identity-checked starting `lower.py` and starting N1/2/5/8 C in its
work directory. C is compared literally, including the starting lowering module
on the same matched CPU compiler. Existing M8/M9 C and modes remain regression
controls. No native compiler changes are required for this batch.

`test_rv_body_wait_scope.py` checks additional real-IR scope and positional API
boundaries. `test_rv_body_wait_artifacts.py --artifacts <M10-real-cases>
--m9-controls <current-M9-regression-cases>` rechecks saved actual observations.
Its invalid C variants refresh fragment association and evidence identity, then
fail specifically on offsets, strides or configuration use. It also checks the
actual C1 final-drain boundary without generating or running a device artifact.

Before a subsequent executable body-wait change, close its specific implicit
ordering/wait-effect and resource obligations. Address reuse needs retained
completion or a separately validated storage/version plan. The local TR/GR fact
does not authorize either transformation. Re-audit the applicable contract and
actual candidate; do not borrow the no-new-work tail-wait proof.
