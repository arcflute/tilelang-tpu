# M5: evidence admission and independently checked mapping descriptions

M5 describes finite plans without applying them. Descriptions are immutable JSON
snapshots with `executable=false` and `execution_authorized=false`. A successful
synthetic check cannot authorize a device operation. No new SDK API, native
address, synchronization, operation order or numerical behavior is emitted.

## Interfaces and trust boundaries

```python
artifact = lower(func, target="tpu -mcpu=bm1690e -tpu-programming-model=rv",
                 runtime_only=True, rv_taskgraph="explain",
                 rv_mapping_preview="describe")
diagnostic = artifact.rv_analysis["mapping_preview"]
```

The new option defaults to `off` and requires `explain`. Existing off, explain,
bounded and async_bounded behavior is preserved. The mapping path reads the
actual source/sidecar produced by that same compilation, without invoking
codegen again. Exceptions return a failed diagnostic while preserving C.
`rv_mapping_source_identity` optionally binds the offline caller's verified CPU
library and compiler-source provenance. It is an observation, not a semantic
credential. Missing provenance remains an explicit obligation. Use the existing
guarded CPU-only bootstrap; ordinary convenience imports are not audited here.

`rv_evidence.py` distinguishes code observations, wrapper observations, limited
experiments, reviewed guarantees, synthetic assumptions and compiler policy.
Records bind exact target/programming-model/SDK/code/mode scope, operations,
field/value, source locator/digest/summary, and supported/unsupported scope.
Structured contract/context digests use canonical JSON; generated-C digests
hash the raw UTF-8 source. Source identity alone does not establish meaning.

Admission is per field. Execution completion, source reuse, target reuse,
device visibility, host visibility, configuration capture and configuration
reuse remain distinct. `known()` has not been broadened to accept an evidence
label. The reviewed real-provider registry is intentionally empty. A future
real guarantee requires a code-reviewed exact record and matching scope;
candidate strings, `proven=True`, a source hash or a finite successful run
cannot grant it. Explicit synthetic assumptions are usable only in their
synthetic program/contract/context. Compiler policy may shrink an established
task budget, but cannot enlarge physical capacity/credits or remove reservations.

## Description and independent check

`rv_backend_mapping.describe_mapping` takes program, plan, contract, independent
resource context, current plan-validation snapshot, evidence bundle, rule set,
and optional actual-C observation/provenance. It records:

* Configure and issue positions, stable source and iteration IDs, instruction
  class, logical access, allocation/version, and full native coordinate metadata.
* Wait positions, explicit covered tasks, admitted wait granularity, instruction
  classes and six separate completion/reuse/visibility rights.
* Final consumers, resource/region bounds, evidence and unresolved obligations.

`rv_mapping_verify.check_mapping` does not import the mapper or trust its success,
counts, grants or final-state summaries. It rechecks the input plan independently,
readmits evidence, compares every mapped event and operand to the original plan,
and rebuilds a plan from checked mapping events for a fresh lifetime/resource
check. Basic wire types and geometry may be shared; final mapping acceptance is
not shared with production. JSON comparisons distinguish boolean and integer
values, including native addresses. An INVALID violation takes precedence over
UNKNOWN obligations.

Inputs, validation, evidence, rules, actual C/provenance and the mapping snapshot
are all fingerprinted. `MappingResult.is_current(...)` must be checked before
reuse. Changing any input invalidates the previous result. A fabricated cached
plan verdict cannot replace a fresh independent check. The snapshots do not
mutate when callers modify `as_dict()` results.

Selective and global waits are different rules. Renaming a call or changing
`covers` cannot reuse old validation. `repropose_global` is an explicitly
synthetic helper: it makes a new contract, reruns the M4 proposer, and obtains
fresh plan validation. There is no real arbitrary-task-set SDK wait mapping.

## Actual C observation and its boundary

`rv_c_observation.py` implements a finite extractor for the current rank-two
FP16 Copy/Add output format, not a C compiler/parser. It checks the final
function/wrapper, call sequence and parameters, descriptor definitions/uses,
tensor shape/stride/address origins, global parameter and view offsets, native
per-lane allocation observations, and a single static loop of at most eight
iterations. Total observation is capped at 128 tasks and 512 KiB of C.
Unrecognized statements, calls, controls or ambiguous fragments stop matching.
Zero times an unknown function is not treated as side-effect-free arithmetic.
Nonzero local views need an exact lane/bank map and remain unsupported.

The IR adapter adds parameter/data-variable origins from actual IR operands.
The C checker uses those origins and native allocations, rather than merely
comparing a table to itself or accepting a total hash. Sidecar text matching is
one check; additional negative tests alter C and sidecar together and still
detect mismatched shape/stride origins or unsupported statements. Native
address equality never flattens lane/bank/layout/padding coordinates.

Current real Copy N1, Add N1, dependent Add N2 and Add N5 have matching supported
C structure but UNKNOWN semantic admission. The observed `rvt_sync_i` request
does not establish source release, host visibility, descriptor ownership or tag
reuse. `rvt_fence` is not substituted for completion. Historical SDK/CModel
observations are not default hardware guarantees. All descriptions keep backend
lowering `NOT_IMPLEMENTED` and execution permission false. UNKNOWN does not
assert an error in the original program.

## Validation and next boundary

The positive mapping comes from the automatic M4 four-task/two-version proposer:
issue w0/w1, wait, issue r0/r1, wait. Both explicit-set and all-prior synthetic
capabilities are checked. The completion oracle consumes the independently
checked mapping events and explores different completion orders, not forced
serial execution. Its atomic read/write-at-completion model is limited to six
tasks/exact uniform per-lane cells and a stated finite state cap; exhaustion is
unverified, not proof. It is not CModel or a hardware simulator.

Tests reject omissions/duplicates, wrong operands/versions/native geometry,
configuration changes, wait-scope/category changes, future/uncovered tasks,
missing drain, completion-to-visibility promotion, resource escalation, fake
evidence, synthetic-to-real leakage and stale identities. Four real cases retain
byte-identical C in all five modes without normalization. No device/model test,
SDK build, performance claim or trusted cost is introduced.

The smallest future backend entry is a **single-core, original-address,
original-order Copy plan with a matched global completion contract**, before
version/address changes or selective waits. It still needs reviewed operation
effects, wait coverage/tag ownership, source/target/configuration release and
device visibility; host visibility remains a separate host-runtime obligation.
Any asynchronous extension additionally requires independently evidenced command
credits and configuration capture/reuse. Missing these keeps original C intact.
