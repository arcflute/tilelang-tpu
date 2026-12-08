# M6: quarantined serial RV lowering and kernel/host boundaries

M6 adds a real addressed-IR codegen prototype, not an executable RV backend.
`rv_lowering_preview="draft"` requires `rv_taskgraph="explain"` and defaults to
`off`. It leaves `CompiledArtifact.kernel_source`, device IR, native allocation
and the normal wrapper unchanged. There is no apply mode or SDK build path.

## Independent verification goal

The default `verify_plan` call still checks the full chain, including host
visibility for GMEM outputs. `kernel_context` supplies a separate, fingerprinted
caller context. Changing a candidate's `final_consumers` cannot select that goal;
`["host"]` remains the plan schema in both modes.

Kernel verification retains execution completion, all source/read leases, pending
writes and configuration ownership at exit. Only host visibility is exported.
The immutable validation snapshot includes output object/version, region, final
cells and producer, established rights, outstanding host requirements, and
program/plan/contract/context/code identities. `check_handoff` reconstructs those
obligations; deleting them or changing the goal/code expires the result. Even a
valid synthetic kernel and a bound handoff are not a verified host runtime or
execution permission. An invalid kernel has no valid host handoff.

Rights are not a universal `done` bit. A load must make its result visible before
the store reads it. Shared configuration must be reusable before reconfiguration.
Source/write/configuration leases must be settled by return. A final store with
no later device reader need not grant device visibility, but still exports host
visibility. No early configuration capture assumption is needed when reuse is
established at a preceding wait. The serial goal additionally requires every
prior operation to complete before a subsequent issue. Its conditional maximum
of one outstanding operation is a plan demand, not an invented queue capacity.

## Narrow lowering path

The pilot accepts one single-core, noalias FP16 GMEM→LMEM→GMEM Copy, one complete
static rank-two tile, original task order, original v0 storage and descriptor
numbers. The original IR must have one supported CPU kernel frame and only
single-iteration serial/unrolled loops. Add, multiple tiles, alias uncertainty,
unknown control, partial tiles and explicit extra effects retain the normal path.
`tir.noalias` is an input IR precondition, not a claim that runtime pointers were
checked. Hidden SDK effects remain unknown.

`rv_serial_lowering` builds configure/issue/global-prefix-wait events from the
public tasks and bindings. It requires a current independent plan result;
INVALID/stale inputs are rejected. UNKNOWN inputs can produce only a quarantined
draft. The native `target.describe.tilelang_rv_lowering_draft` extension walks the
same addressed IR and uses the original Copy/configuration emitters. It consumes
the event task origins and wait rules, emits an intermediate wait after load,
and emits final drain in the original wrapper. It does not insert text into the
finished C or template a fixed kernel. Lowering does not repeat the compiler
pipeline or address assignment.

The current evidence does **not** admit tag ownership/reuse, global wait coverage,
source release, device visibility or configuration reuse for a real target.
Thus M6 uses the unadmitted branch:

* Wait calls contain distinct **unbound parameter names**, not allocated tags or
  claimed legal engine values. They describe a requested global wait, not an
  established SDK contract.
* The first directive is an unconditional `#error`. Defining the placeholders
  does not make the draft compilable. `executable_source()` always refuses.
* The draft exists only in the diagnostic sidecar, never normal `kernel_source`
  or a build/execution index. Automatic application is unavailable.
* Reference C, lowering rules/evidence and candidate C have separate identities.
  Observing new text does not extend the reference evidence's semantic scope.

This is C-shaped text with unresolved wait nodes, **not complete compilable RV C**.
The empty real guarantee registry and original fallback remain unchanged.

## Independent actual-text inspection

`rv_lowering_check` does not call the lowering producer. It revalidates public
plan/bindings, observes the candidate's actual calls, recovers descriptors and
operand origins, and checks native per-lane coordinates/layout/padding against
the original observations. It checks intermediate wait placement before the
consumer and shared reconfiguration, global-prefix coverage, final wrapper drain
and exact unbound parameters. Reference sidecars cannot substitute for actual C.

The existing finite Copy/Add observer enables stage waits only for this checker.
Unknown formats/controls do not pass. A separate comparison removes only complete,
recognized wait statement lines and the exact quarantine directive, then requires
every remaining byte to equal the reference. That comparison accounts for all
allowed prototype changes, including preprocessor and ABI; it is never used to
claim off/explain equality or to generate C. Normal-path equality uses unmodified
bytes. All returned statuses remain non-executable.

## Validation and limits

CPU-only integration covers the four existing Copy/Add structures in six modes,
two full-tile Copy drafts, sixteen actual-C mutations, fresh and stale plan
coverage, identity/obligation changes, and failure/unsupported fallback. Examples
include a wait after its consumer, altered descriptor/address/ABI/preprocessor,
missing/duplicate issue and missing final drain. Synthetic unit contracts show
kernel-valid/host-open, incomplete rights, distinct capture/completion, and serial
policy violations. They do not establish real hardware semantics.

Next is a reviewed, exact-scope Copy/global-wait provider with explicit tag
ownership, load→store visibility, configuration reuse and exit rights. Once those
specific obligations are closed, the same isolated prototype can bind parameters
and recheck actual C under a new rule identity. Host handoff closure remains a
separate task. Multi-in-flight lowering, version/address changes, SDK build,
model/device execution and performance selection are outside M6.
