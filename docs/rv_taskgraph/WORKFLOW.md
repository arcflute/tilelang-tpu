# Development workflow

* `origin`: `https://github.com/arcflute/tilelang-tpu.git` (formal fork).
* `upstream`: `https://github.com/TongmingLAIC/tilelang-tpu.git`.
* `baseline/sg2260e-rv-77401cb6`: immutable fixed upstream RV starting commit.
* `feature/rv-taskgraph-pipeline`: ordinary additive development commits.
* Future upstream PR target: `feature/sg2260e-rv-support`. M0–M9 create no PR.

Keep checkout, private evidence and build directories separate. Do not modify
an unrelated dirty worktree or use its generated library without identity/ABI
checks. Builds use one job; CPU tests use one worker and one numeric-library
thread. The public validation route is compiler-only: it needs no SDK loading,
model/device execution or profiler. Separately authorized private model batches
must bind their exact artifacts and isolation, reserve the complete entry before
initialization and retain their own persistent limits. A compiler verdict or a
new chat never resets those limits or authorizes hardware access.

For each batch: record baseline/source/library identities, implement the scoped
change, run meaningful offline integration/negative tests, perform semantic and
delivery reviews, then stage an explicit reviewed file list. Commit with the
user's verified identity. Push normally and verify remote SHA. Never reset or
force-push published project history. Private receipts retain errors and original
logs; public commits contain source, tests and concise documentation only.

## Compiler-only validation

Build `tilelang_module` from this checkout against its pinned clean TVM
submodule (`a8a54d2b1f43c23a47f2fc08779654918eae6464`). A matching CPU-only TVM
prebuild may be reused after source/ABI/configuration verification. Do not reuse
a differently patched TileLang library. CMake supports `TVM_SOURCE_DIR` and
`TVM_PREBUILD_PATH`; build `--target tilelang_module --parallel 1`.

```sh
python3 -S -B testing/python/tpu/test_taskgraph_effects.py
python3 -S -B testing/python/tpu/test_rv_plan_verify.py
python3 -S -B testing/python/tpu/test_rv_plan_proposals.py
python3 -S -B testing/python/tpu/test_rv_async_proposals.py
python3 -S -B testing/python/tpu/test_rv_backend_mapping.py
python -S -B testing/python/tpu/test_rv_taskgraph_integration.py \
  --mode analyze --repo /path/to/checkout \
  --compiler-lib /path/to/build/libtilelang_module.so \
  --tvm-lib /path/to/prebuilt/libtvm.so \
  --python-site /path/to/python/site-packages \
  --work-dir /path/to/private/results
```

Use an isolated mount/IPC/network/PID namespace with a private `/dev` exposing
no TPU devices and only the task output directory writable. The bootstrap also
rejects SDK/device reads, subprocess/network activity and non-compiler `dlopen`,
records loaded compiler identity and bypasses package convenience imports.
`--mode` accepts only `analyze` before compiler import. Native ELF dependencies
must be checked separately: Python audit hooks alone do not mediate native
syscalls. Tests never execute generated C, including when selecting a runtime
configuration name during lowering.

The integration test uses real TIR, passes and codegen. It saves input/stage IR,
C, structured graphs and source/library identity outside Git. Off/explain C is
compared byte-for-byte, without normalization. No mock result counts as this
integration check.

## Monthly entry template

Month / batch / baseline / implemented scope / actual offline validation /
commit links / push verification / remaining limitations / next batch.
Do not include SDK material, private source paths, raw device logs or historical
performance samples in this public record.

The M2 adapter fixture runner `test_rv_plan_adapter.py` accepts the same guarded
CLI arguments as the integration test. It checks real TIR scope/control handling
but is counted separately from full codegen cases. M2 changes Python analysis
only; an unchanged, identity-matched M1 CPU compiler library can be reused.
No historical model/device evidence follows from that reuse.

Do not substitute synthetic contracts into real contexts. Record all four
validation input fingerprints and revalidate after any input/plan/contract/context
change. Keep independent validation separate from future proposal production.

M3 previews are bounded analysis objects. Keep original programs/resource
contexts immutable and report real and explicitly projected synthetic results
separately. Recheck after any plan, contract or resource-context change. A stopped
heuristic is not an exhaustive no-solution result, and fewer waits are not a
hardware performance claim.

M4 `async_bounded` has a separate generator state for in-flight reservations.
Keep its global-only and selective synthetic wait models separate from any real
backend API. Explicit command credits count issued commands without established
completion, not engines. The completion oracle runs only tiny synthetic objects;
its state cap must remain explicit and exhaustion must not be reported as safety.
The integration runner also checks the opposite configuration-capture control
while retaining the actual compiler-observed shared descriptor identities.

M5 `test_rv_mapping_integration.py` uses the same guarded CLI as the compiler
integration test and checks four real cases in off/explain/bounded/async_bounded/
mapping modes. Bind the actual CPU library and loaded-source identity in the
diagnostic, and retain raw C, input/stage IR and mapping/evidence outside Git.
Do not treat a source digest, wrapper observation or self-written evidence label
as a hardware guarantee. Mapping snapshots are non-executable. Recheck after
program/plan/contract/resource/evidence/rule/C/provenance changes; never replace
a selective wait with a global name while keeping the old validation result.

M6 `test_rv_lowering_integration.py` accepts the same guarded CPU-only CLI.
The native codegen observation changed: rebuild the affected CPU objects with
one job and bind the resulting library identity before testing. Do not reuse an
M5 TileLang library for the new draft FFI. Preserve the pinned TVM ABI. The unit
entry `test_rv_validation_boundary.py` uses only the standard library.

Keep candidate text outside normal executable artifact selection, and retain
its unconditional compile rejection and unresolved parameters. Never turn a
fresh hash or kernel-only certificate into execution permission. Recheck the
actual candidate after every rule, evidence, code or validation-goal change.
M6 opens no model/device or SDK compilation path and creates no upstream PR.


M9 `test_rv_wait_elision_integration.py` uses the guarded compiler-only CLI.
Its work directory requires identity-checked starting C at
`baseline/N{N}_W32/reference.c` and the M8 full-wait text at `candidate.c.txt`
for N=1,2,5,8. Do not manufacture these references from the new candidate.
It saves the current public-plan preview, actual C0/C1 and all IR stages.
`test_rv_wait_elision.py` is a pure standard-library unit entry.

Keep a relative wait proof separate from whole-kernel and host validation.
Do not broaden its normal-execution observation scope or borrow its permission
for hardware, other SDK builds, general failure behavior or allocator tracing.
The C0/C1 budget domain is separate from the older R/C domain; the private
operator owns persistent reservations before initialization and stops on the
first failure or unknown state. No private model entry is published here.

M10 runs no SDK compilation, model, runtime or device entry. Reuse the matched
CPU compiler when native sources have not changed. New tests are
`test_rv_body_wait_constraints.py` and `test_rv_body_wait_integration.py`.
The integration CLI is the existing guarded CLI; its work directory also needs
`baseline/lower_start.py` exported from the recorded starting commit, plus the
identity-checked starting C fixtures described above. Never construct these
baselines from candidate output. Keep model-only issue observations separate
from synthetic resources, and do not turn a local configuration result into
experiment permission. Public commits contain no SDK excerpts or private logs.

M11 also remains compiler-only. `test_rv_config_hoist.py` uses the standard
library; `test_rv_config_hoist_integration.py` uses the guarded integration CLI
and the same identity-checked starting artifacts as M10. Preserve the original
full-wait control separately from the proposed event order. Inspect actual C
definitions, including metadata/stride dependencies, without treating a fresh
hash as semantic admission. UNKNOWN commutation blocks the new native emitter;
no analysis object is accepted by a model experiment API. Do not regenerate
starting fixtures from the implementation being checked.

For [M45–M47](M45_M47_NATIVE_SCOPES.md), run the writer, domain and scope
reader unit fixtures independently of CPU integration. Verify the native
library and its complete header dependency set before testing the isolated
V3 observer. Preserve both protected outputs, the exact selected assignment,
the pre-control safety check and all charged replay attempts. Check the
ordinary kernel again after an injected failure. A diagnostic text must never
be submitted to a build or execution path.

For [M48–M50](M48_M50_LOAD_REFERENCE.md), verify the original serial control,
the full selection and both raw C identities before requesting matched
addresses. Charge all original trials and the additional trial together.
Replay the role and instance unit fixtures with the standard library.
Keep host records outside the compiler and supply only a pinned projection.
Check identity, producer order and each right separately. Never transfer a
serial observation to a mixed marker or a production provider.

For [M51–M53](M51_M53_ORDER.md), freeze the original material and validate
the role assignment before consuming its module. Check the control-free
sentinels and keep the V3 controls in a separate regression. Compare
native byte ranges with the verified views, configurations and issues,
then replay ordered values and both read gates. Preserve the unconditional
guard on every diagnostic. Test direct native refusal, a coordinated
receipt mutation and valid recovery in one process.

For [M54–M56](M54_M56_DESCRIPTOR.md), use the compiler-only descriptor
fixture after the ordered study regression. Retain the original role
receipt, independent address charges and allocated IR. Compare both
register arguments and every wait prefix. A V2 with multiple paired
groups cannot serve as the single-boundary comparison. Keep offline
module fingerprints, task-level fault projections and instance
observations in separate records. Never route a description into a build.

For [M57–M59](M57_M59_LAYOUT.md), retain the role trial before adding
the explicit serial layout option. Check both raw identities, then the
task permutation, generations, address replay and stage witnesses. Use
the serial layout integration fixture in a compiler-only process. Keep
row routing tests and single-use stub claims independent of that process.
A stale input, exhausted replay budget or missing observation must never
authorize a runtime call.

For [M60–M62](M60_M62_SERIAL_OBJECTS.md), use the compiler-only
serial object integration fixture. Retain both original guarded texts
and the two independent allocation images. Compare the new observations
per issue and at the wrapper. Check object relocations and argument
provenance separately. Keep this material outside runtime and cache
paths. Run host evidence tests without a vendor runtime.

### Paired serial model sources

Use the explicit [serial model test request](M63_M65_SERIAL_MODEL.md)
only with the checked two-tile role comparison. Preserve both assigned
images and raw texts. Verify object calls and linked relocations before
interpreting an external observation. Assess the complete diagnostic
stream, process exit, cleanup and returned frames before crediting each
case. A failure blocks the next case even when all output bits match.

For [one independent pair](M66_M68_FIRST_PAIR.md), preserve the original
role assignment and the protected descriptions. Request the three new
test units only in the compiler fixture. Check full instruction prefixes,
register generations and typed source segments before static object
inspection. Keep the grouped cases outside loading and execution.
Validate each host observation against a prior diagnostic profile and
require the complete terminal record before accepting a successor.

For [pair subsets](M69_M71_PAIR_SUBSETS.md), begin with the checked
serial role comparison. Supply per-site evidence in original pair order.
Compare the automatic winner against exhaustive enumeration, then
decode each protected text against the allocated views. Record the
per-group leases and both read witnesses separately. Preserve any
upstream search limits and keep the generated sources out of build
and execution paths.

### Work-item and typed-graph experiments

Use the [bounded study workflow](hierarchical_study.md). Check the full output
domain separately from local schedules and validate the actual allocation
after every refinement. Keep experimental scores and selection inputs apart
from confirmation data. A failed or incomplete execution cannot be admitted
as a successful observation.

### Joint rank and local scheduling

Follow the [bounded search checks](frontier_study.md) for the experimental
path. Retain separate records of logical order, realized placement and
reachable commands. Repeated states do not justify ending the entire search.

### Output panels

Follow the [cross-output study](panel_study.md) for the explicit NT and typed
experimental exits. Validate the SSA consumer graph and all rank partitions
before checking physical allocation, reduction modes and reachable commands.
Keep partial-domain diagnostics separate from full-shape validation.

## Comparing fixed implementations

Use the [scaling study](scaling_study.md) to choose one kernel family before
varying the work-item count. Retain the ownership map, full logical domain,
input identity, lowered operations and output slot releases. Compare like
shapes for strong scaling and equal work per participant for weak scaling.
Record a shared point once when the input, executable and protocol coincide.
Keep diagnostic workloads separate from selection and from held-out comparisons.

## Checking scan projections

Follow [the operand provenance checks](scan_provenance.md) before using
any new scan projection. Start with isolated CPU tests in the TPU test
directory, then verify the actual allocation and each reachable path.
Keep the original input and image identities when recording a rejection.
An independent build can supply a relocation control. Keep that control
separate from any previously measured artifact.

## Scan and panel regression checks

From `testing/python/tpu` run the CPU checks below before using the optional
[scan and panel transformations](scan_panels.md).

```sh
python3 -B -m unittest test_rv_scan test_rv_scan_exponent test_rv_scan_table \
    test_rv_partial_schedule test_rv_panel_waves test_rv_panel_estimate
```

The standalone checks do not grant hardware access. Validate independently
pinned allocation, source and reachable command evidence for each new image.

## Inter-iteration NT checks

From `testing/python/tpu`, run

```sh
python3 -B -m unittest test_rv_panel_iterations test_rv_panel_iteration_decode \
    test_rv_panel_waves test_rv_panel_consumer test_rv_panel_cost test_rv_panel_estimate
```

Run `test_rv_nt_iterations_integration.py` only through the isolated analysis
bootstrap with the matching CPU compiler. Compare both generated sources,
assignment IR, rank-local operands and drains. See the [iteration design](cross_iteration.md).

## Physical panel projections

From `testing/python/tpu`, run

```sh
python3 -B -m unittest test_rv_panel_physical test_rv_bank_policy \
    test_rv_panel_cost test_rv_panel_estimate test_rv_panel_iteration_decode
```

Check the rolled and expanded issue streams with the same lease contract.
Check explicit placement against the independent decoder before comparing
command paths. See [Physical panel events](physical_panel_events.md).

### Weight resource changes

From the test directory, run the following CPU regressions using the same
package setup as the panel projection checks.

```sh
python3 -B -m unittest test_rv_panel_binding test_rv_panel_physical \
    test_rv_bank_policy test_rv_panel_iteration_decode
```

Retain a default-path comparison. Check real placements and both decoded
operand streams separately before interpreting any cost estimate. Follow
the [resource binding notes](resource_binding.md) for feedback attempts,
configuration histories and calibration scope.

## Queue model regression

Run the two [standalone examples](queue_scheduling.md) from the checkout root. Include `test_rv_queue`, `test_rv_queue_typed`, `test_rv_queue_cuts`, `test_rv_queue_panels` and `test_rv_observable_probe` in the isolated CPU suite.

## Panel scheduling regressions

Run the [standard-library panel examples](granularity.md) and include `test_rv_granularity`, `test_rv_ready_frontier` and `test_rv_refinement` in the CPU suite.
