# M7: scoped serial Copy binding and isolated model admission

M7 adds a separate `rv_lowering_preview="model_text"` diagnostic. It requires
`rv_taskgraph="explain"` and an exact `rv_model_build_identity` record matching
the reviewed model build set. The normal `kernel_source` remains unchanged.
The earlier `draft` entry keeps its unbound parameters and unconditional compile
rejection. Neither entry is an application or device-execution mode.

The pilot remains one single-core FP16, complete static rank-two Copy tile:
GMEM → original LMEM allocation → GMEM. Explicit IR `noalias`, original order,
original descriptors, strides, per-lane envelope/padding and wrapper ABI are
required. Add, multiple tiles and unsupported control retain normal C.

## Separate decisions

| Decision | Current result |
| --- | --- |
| Native emission consumes public configure/issue/wait events | Supported in the pilot |
| Bound candidate C parameters and placement match those events | Independently checked |
| Offline model/static cross compilation | Separate identity-bound private build permit |
| General kernel semantic admission | UNKNOWN; no new `known()` shortcut |
| Full-chain host visibility | Separate, unclosed compiler obligation |
| Narrow isolated model experiment | Explicit operator authorization plus live isolation, exact inputs/artifacts and a complete-entry budget |
| Hardware execution, concurrency or performance | Not authorized or established |

`rv_model_binding.py` selects a new model-only parameter rule. The immutable
internal build list prevents a mutable caller catalog from changing the reviewed
set. Similar target names, conflicting target attributes, SDK/mode differences,
invalid parameter width and changed rules fail admission. Opaque build hashes
are identity selectors, not proof of semantic claims. A new analysis scope keeps
the original generated-code scope in provenance and retains UNKNOWN contracts.

`rv_serial_lowering.py` passes the actual public event sequence and bindings to
a separate native emitter entry. It does not splice final C or provide a
handwritten kernel. The native emitter uses the original Copy emitters and adds
the intermediate and final waits at their event positions. Bound text has a
private-build guard; normal artifacts never select it. A build permit requires a
fresh independent inspection and binds the compiler, purpose and all analysis
inputs. Compiling for static inspection does not authorize loading that ELF.

`rv_lowering_check.py` independently observes actual C, configurations and
operands. It checks each wait's parameters and placement before consumer and
configuration reuse, global-prefix coverage and final drain. Every other byte,
including preprocessor and ABI, must match the original source. Identity changes
cannot hide a missing wait, wrong address or configuration. The original C
comparisons across diagnostic modes are literal, without normalization.

`rv_model_experiment.py` supplies pure permit/budget checks; it imports no SDK,
loads no runtime and contains no launch function. Its trusted inputs come from
the operator's private isolation runner, not from the candidate. The permit is
an auditable experiment receipt, not a cryptographic security credential or a
semantic legality certificate. The private runner must check current files,
private namespaces/devices, read-only dependencies and child inheritance before
loading any model library. Changes invalidate the receipt. Hardware scope is
always rejected. Host transfer completion, return values, bitwise outputs,
inputs and guards are separate checks after kernel completion.

## Budget and evidence limits

The complete entry includes initialization/module work, implicit poll submissions
and cleanup. The reviewed recipe reserves its whole upper bound before any model
initialization. It cannot lower that bound to fit more cases. An unchanged source
hash does not prove that an unrecorded internal task ran; inferred internal
submissions and explicit calls are counted separately in private records.

A model wrapper and its atomic execution mode differ from a hardware tag protocol.
A successful finite Copy experiment does not establish board tag initialization,
read-clear ownership, reuse, visibility, general scratch effects or concurrency.
No synthetic assumption or model receipt promotes the real backend's capabilities.

## Validation and next boundary

Pure negatives cover width/engine, build/target/mode mismatch, actual aliasing,
mutable catalogs and stale permissions. Real CPU compiler cases cover two tile
sizes, literal default-C preservation, altered actual C, unsupported/failure
fallback and mutated build/experiment identities. Existing kernel/host and
unbound-lowering regressions remain in place. Detailed artifacts and model
observations stay private; the repository contains no SDK, document images,
model binaries or device logs.

Before multi-task/cross-iteration work, add a reviewed contract for the particular
rights actually consumed, retain host obligations, independently validate the
new lifecycle and complete-entry budget, and obtain a new experiment scope.
M7 is serial connectivity, not a pipeline or a performance optimization.
