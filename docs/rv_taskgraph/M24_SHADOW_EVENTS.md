# Bounded public events in isolated Shadow IR and C

`lower(..., rv_shadow_schedule=spec)` is an explicit, offline diagnostic exit.
It requires `rv_taskgraph="explain"`, `runtime_only=True`, and no host/device
build. `spec` has the same program, plan, contract, context and storage request
inputs as the M23 storage observation. Ordinary `kernel_source` is unchanged.
There is no automatic synthetic fallback.

The consumer freshly checks the plan and kernel-return leases, reuses M22/M23
live-node/request checks, then consumes the supplied event order. It does not
choose a schedule. The supported subset is one single-core PrimFunc, bounded
static full rank-two FP16 load/store Copy, noalias, canonical materialized
storage, at most 32 tasks, 16 slots and 128 events. Configuration and issue must
be adjacent for each task. Global stores retain their original relative order.

Each actual reordered Call carries a source span bound to the original storage
IR and program. Its source task/origin/iteration remains distinct from its new
position. A sidecar binds each all-prior abstract wait to the exact prefix of
actual Copy nodes. Every task is emitted once and an explicit final abstract
wait is required. All writes, including overwritten values, remain present.

The reordered unaddressed IR goes through native allocation problem export,
default allocation and, if needed, the existing replay interface. All used
slots are independently reserved using measured size, alignment and capacity.
The candidate's assumed addresses are not fixed placement requests. The plan
copy is rebound to actual geometry and checked again; source dependencies and
program order remain unchanged.

`target.describe.tilelang_rv_shadow_schedule` is a separate native outlet. It
checks event shape, node identity, unique task coverage and wait prefixes, then
uses the existing Copy emitter for metadata, TR/GR configuration and issue.
It emits `__tilelang_shadow_wait(event_id);` at the checked boundaries. That
symbol is an internal observation marker with **no SDK implementation**.
The text starts with an unconditional `#error`; the original ABI wrapper and
its SDK wait remain. The old fixed-loop draft entry is not widened, and old
private-build admission rejects this artifact kind.

Independent checks read actual TIR ownership, source tags, operand geometry,
slot addresses and per-source Copy value routing. A separate C check counts
and locates each real marker statement, then projects only those recognized
statements to whitespace for the existing strict metadata/configuration/C
observer. Comments do not count as markers. Original text identity is checked
before projection; native logs must agree with the text. M23's original-order
checks remain unchanged.

The completion oracle has a limited full-tile adapter. It preserves task and
configuration identities and uses checked native slot separation; it does not
divide per-lane bytes by tensor elements. Atomic completion and capture remain
explicit synthetic assumptions. Larger cases exceeding its existing six-task
bound report `BOUNDED`, even when full plan/IR/C checks pass.

The N2/N5/N8, two-live-local, fan-out, overwrite and N1 controls use existing
automatic synthetic candidates. An independently validated manual load-order
variant verifies that the emitted order follows the plan. The storage request
checker now compares simultaneous-retention pairs as an unordered relation
with multiplicity, so a legal source-order permutation does not cause a false
mismatch. Missing or duplicated relationships still fail.

Successful diagnostics distinguish:

- `shadow_event_order_applied=true`: actual isolated IR order was constructed.
- `shadow_schedule_text_generated=true`: native isolated text was generated.
- Separate IR, address, plan, C and bounded completion results.
- `production_schedule_applied=false`, `H=0`.
- `real_backend_admission=UNKNOWN`, `SDK_wait_binding=UNBOUND`.
- Execution, board and automatic application remain false.

Counts record completed construction/generation even if a later check fails;
such partial artifacts retain rejected status and cannot be used as successful
candidates. This is not an executable RV synchronization mapping, a CModel test,
a hardware overlap claim or a performance result.

The next engineering unit is a bounded wait-binding/admission contract for
this event subset. It must establish completion coverage, source release,
target visibility, configuration capture/reuse, credits and relevant implicit
effects under a matched real entry. No model/device execution is authorized by
these offline artifacts.
