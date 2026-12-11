# Conditional model wait binding for Shadow schedules

The explicit offline `lower` option `rv_model_wait_binding={"builds": ...}`
requires an existing `rv_shadow_schedule` request. Ordinary `kernel_source`
and the M24 UNBOUND outlet retain their meanings and bytes. No automatic
synthetic projection, build permit or execution entry is added.

The new `rv-model-prefix-wait-v1` rule describes a reviewed implementation
branch of the exact four-library model build. Its canonical tag is zero because
this model wrapper ignores that argument; engine zero selects both command
snapshots and the auxiliary poll. These are model implementation deductions,
not board tag allocation or physical engine guarantees.

Normal full Copy encodes one data descriptor in the reviewed branch. Descriptor
length is not a count of commands. Command storage precedes a conditional queue
submission, and normal issue can also reach a counter-reset path. Consequently
the rule explicitly requires preserved encoding, enabled/open submission, stable
F/core/engine objects, a coherent period without intervening reset or wrap,
accounted relevant producers, valid model memory and noninterfering cleanup.
Compilation does **not** establish these runtime conditions.

Within those predicates, command data processing precedes completion publication
and the corresponding snapshot wait. Source/target reuse and device visibility
are conditional on that data path and backing, not inferred from a counter
alone. Configuration reuse after completion is distinct from capture at issue.
Host visibility, queue credits, complete implicit effects and board semantics
remain ungranted. Previously completed work and each new prefix are recorded
separately at repeated waits; no historical task IDs or epoch fields are invented.

The compiler reuses M22/M23/M24 live request, node, storage and event checks.
It reloads the real source module, revalidates native replay allocation, and
binds the resulting live module. TVM serialization identity changes are checked
against saved text and node facts before a new binding is formed. It constructs
a **separate real observation from the original real program**, preserving
source order and dependencies and using actual native geometry. The real
contract remains unknown: synthetic capture, credits and envelope precision
are not copied. Already-loaded CPU library handles and source identities are
checked; no SDK library is loaded to establish identity.

The new native `target.describe.tilelang_rv_conditional_model_wait` outlet uses
the same finite actual-node/event validation and Copy emitter. It emits
`rvt_sync_i(0, 0);` at the supplied wait boundaries, retaining the original
wrapper wait. Its distinct artifact kind is
`RV_SHADOW_CONDITIONAL_MODEL_WAIT_TEXT_V1`, with an unconditional first
`#error`. The old private-build interface explicitly rejects that kind.
No macro or caller permission flag enables compilation or execution.

The independent check parses the actual SDK call statements and their positions,
checks parameters/counts and native-log agreement, and applies the unchanged
strict configuration/metadata/address observer through an individually counted
structural projection. The producer never rewrites C text. Rehashed C mutations
still fail. Local conditional mapping, instantiated rights, real plan validation,
kernel exit and host obligations are separate results.

N1, N2, N5 and a legal independent-load permutation have fresh CPU/native
observations. Full real plans and kernel exit remain UNKNOWN; instantiated
rights are empty. This is conditional offline text generation, not a device
pipeline, a numerical model test or a performance result. H and production
application remain zero.

The next finite unit is to establish the coherent-period predicate for one
matched entry: bind the issuing F and core to the completion objects and exclude
or model the actual issue-side reset transition. Keep other unknown conditions
separate; no model or board experiment follows automatically.
