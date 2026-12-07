# M4: bounded asynchronous plan previews

M4 adds automatic, dependency-driven **offline** plans with multiple issued
tasks and waits at visibility, reuse, configuration or command-credit barriers.
It does not apply plans to TIR, change native allocations or generated C, lower
new waits, run devices, or claim speedup/physical overlap.

```python
artifact = lower(func, target="tpu -mcpu=bm1690e -tpu-programming-model=rv",
                 runtime_only=True, rv_taskgraph="explain",
                 rv_plan_preview="async_bounded")
preview = artifact.rv_analysis["plan_preview"]
```

Use the guarded compiler-only bootstrap in [WORKFLOW.md](WORKFLOW.md). Ordinary
package convenience imports are outside that bootstrap's execution boundary.
`off` is still the default; `explain` and M3 `bounded` remain available. The
sidecar consumes the current compilation's actual IR/allocation/configuration
observations. Analysis failure or budget exhaustion leaves the original C path
unchanged. Real-target previews retain unknown SDK/effect/completion/resource
facts and cannot silently substitute the synthetic projection.

## State and scheduling

`rv_async_proposals.py` uses whole-region reaching definitions and two aligned
address slots per input allocation family. It keeps these distinct:

* unsent tasks and issued tasks;
* execution completion, source reuse, target reuse, device/host visibility, and
  configuration release (separate rights, never one completion boolean);
* in-flight read/write reservations and values with future consumers;
* actual configuration identities observed during codegen, including shared
  descriptors, and their in-flight uses.

A completed value with a future consumer still occupies its reservation. An
issued consumer keeps its source reservation until source release is established.
The last issue does not end a lifetime. LMEM WAR/WAW renaming is tentative;
original dependencies, distances, RAW/value lineage and numerical order remain
in the plan for independent checking. Explicit numerical order requires prior
execution completion, not just submission order.

Both policies select among tasks that can issue in the **current** asynchronous
state. `async_ready_first` prioritizes input preparation and dependency-chain
height. `async_memory_pressure` prioritizes lower remaining-value/live storage.
Neither uses operator names, measured latency, engine independence or a solver.
If no task can issue, a wait covers blocking prior tasks at the admitted rule's
granularity, with reasons identifying visibility, source/output/configuration
reuse, credits or final drain. The producer updates each granted right and tries
again. It always drains pending tasks and establishes final output visibility.
It does not merge waits across issues or discard coverage to improve counts.

A bounded one-step dead-end check asks whether any next task could fit after a
hypothetical admitted drain. This lookahead does **not** grant completion in the
actual candidate. Complete candidates alone go to `verify_plan`; the verifier
is never consulted to pick intermediate generator states.

## Contracts and independent resource inputs

The test contracts distinguish:

| Coverage | Meaning in this finite test model |
| --- | --- |
| `all_prior_tasks` | Every task issued before this wait, including previously completed tasks. A subset claim is invalid. |
| `explicit_prior_tasks` | An explicit set of already-issued task identities. Future/unissued identities are invalid. |

These are synthetic capabilities, **not identified SG2260E APIs**. A global-only
contract never receives a selective candidate disguised as a lowerable plan.
The first async producer requires one rule that grants all source/target/config
reuse, completion and device/host visibility rights for the used instruction
classes. Partial/unknown rules remain independently checkable, but their
composition is outside this producer's supported scope.

`rv_resources.resource_context` now includes a sourced `outstanding_commands`
fact and fixed definition `issued_without_execution_completion`. It measures
command credits not yet released by established completion, **not engines or
physically concurrent execution**. Capacity, reserved areas, live-byte budget,
version limits and command credits are independent inputs bound to original
program/scope identity. A candidate cannot raise them. Missing real credits stay
UNKNOWN. Synthetic fixtures explicitly set their credits; the older structural
projection declares 32, while M4 projection callers must supply the value.

Geometry remains per-lane with native alignment, bank/lane dimensions and
padding. The async producer requires comparable exact envelopes in its declared
synthetic model; it does not flatten uncertain real layouts. Future consumers,
in-flight reads and unfinished writes all contribute to the live interval union.

## Independent verification and execution oracle

`rv_plan_verify.py` independently reconstructs original cell histories and checks
candidate events, values, versions, addresses, configuration and rights. M4 adds
global-wait coverage, independent outstanding-credit bounds and explicit
numerical completion. Known violations remain INVALID even if another command
has unknown completion; absent facts remain UNKNOWN. Result fingerprints cover
program, plan, contract and context. Changing any input invalidates the snapshot.

`rv_completion_oracle.py` is a separate small test interpreter with no compiler,
generator or validator imports. It enumerates host-event/device-completion
interleavings; tasks may complete in any enabled order. Reads and writes occur
atomically at task completion in this explicit synthetic model. It checks the
original values and configuration at completion. This tests a different path
than issue-time abstract reservations; it is not a hardware timing simulator.
The limit is six tasks and normally 30,000 explored states (hard cap 100,000).
Exhaustion returns BOUNDED, never a proof that all executions are safe.

## Results and their limits

The automatic four-task example `w0(x), r0(x), w1(x), r1(x)` with two disjoint
versions and two command credits produces, under both policies:

```
issue w0       # x/v0
issue w1       # x/v1
wait w0,w1
issue r0       # x/v0
issue r1       # x/v1
wait r0,r1     # global-only model instead covers all four prior tasks
```

Independent validation passes under the declared synthetic contract: peak live
storage 128 bytes/lane, peak outstanding 2, two waits. M3 full-wait control has
four waits and peak outstanding 1. One command credit or a 64-byte live budget
serializes the generated plan. Tests reject wrong coverage, early consumers,
early reuse, overlapping versions, recurrence bypass, configuration overwrite,
credit overflow and missing final drain. The oracle covers all four completion
orders of the two writer/two reader waves, plus multi-consumer/configuration
controls and a deterministic 36-context, three-policy matrix.

Real Copy/Add/chain/static-loop IR feeds the same mechanism. Off/explain/M3
preview/M4 preview C is compared byte-for-byte. Real plans remain UNKNOWN;
explicit projections separately record source digest, geometry/effect/alias
assumptions, capacities, credits and wait granularity. They retain shared state
IDs. With capture-at-issue false, those shared descriptors force waits. A true
capture assumption is explicitly labeled, compared with the false control and
never installed as a real default. For example, a 20-task projected Add loop
with 384 bytes/lane, two credits and assumed capture uses 11 waits; the full-wait
control uses 20. This is a model structure observation, not measured performance.

Bounds: 32 tasks, 64 accesses/states per task, two slots per allocation family,
three candidates, default 1,024 fit evaluations per policy (maximum 4,096).
Dynamic/control uncertainty, partial reaching definitions, aliases, unknown
effects, nonlocal configuration definitions and unknown wait rights stop the
heuristic explicitly. A greedy/resource/budget stop is not an infeasibility proof.
The original unmodified path remains the fallback. M4 neither enables trusted
costs nor implements real event lowering; version-matched backend evidence and
an independently checked mapping are prerequisites for that next step.
