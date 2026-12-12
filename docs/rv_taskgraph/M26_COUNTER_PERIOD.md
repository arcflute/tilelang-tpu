# First-entry counter-period diagnostics

The existing explicit conditional-wait outlet now includes a bounded N2
counter-period diagnostic. It rechecks the current real-source observation,
actual C, native IR identity and issue prefixes. The result separates the two
body waits from the retained wrapper wait and records the still-unestablished
entry seed. N1 and N5 retain their existing M25 results; the new entry analysis
does not claim to cover them.

The reviewed model branch samples a thread-local unsigned 32-bit threshold at
each issue entry. It increments submission state before the conditional queue
submission and tests both post-submission counters for **equality**, not a
greater-than-or-equal threshold. Normal data completion increments a separate
engine completion counter. Control commands can set that counter instead.
Individual zero-initializing constructors do not establish that the selected
live objects share a completed command prefix.

The finite synthetic checker keeps issue, enqueue, completion, wait and reset
substeps separate. It rejects omitted or delayed submissions, wrong object
lifetimes, incorrect prefix claims and unsupported reset shortcuts. Unknown
initial values or writers remain UNKNOWN; known errors take precedence.
Wrapping counters do not acquire a monotone-prefix proof. Reset control
generators temporarily change the snapshot before restoring the requested
target. Numeric equality alone is not an acknowledgement that a pending
set-zero control has executed.

Synthetic traces are explicit test inputs, with at most 128 transitions. They
check individual interleavings, not all possible initial states or schedules,
and cannot instantiate the real provider. A positive reset trace includes
explicit control completion; it is not a proof that every model reset has that
property. The independent saved-report check does not invoke the diagnostic
producer. Full replay also reruns the existing M25 source/request/Shadow
binding check, rather than accepting its stored verdict.

For the fixed four-Copy N2 prefix, the conditional no-reset targets are
symbolic submission base plus two and four normal data descriptors. This
deduction requires the same live F/core/engine/port, preserved normal enqueue,
no intervening reset or wrap, and the complete relevant producer prefix.
The active threshold and initial completion relationship are not inferred
from a fresh process, small N, pointer equality or a large completion number.

The first-entry relation remains UNKNOWN. No capture, credit, visibility,
kernel-exit or host obligation is promoted. No provider or native emitter is
changed, and no SDK operation is performed. Ordinary C, M24 UNBOUND text and
M25 conditional text remain distinct and unchanged. H and production
application remain zero; compile protection and execution restrictions remain.

Regression uses literal historical R/C0/C1 text. Fresh-compilation fallback
checks compare actual TVM modules, all node facts and exact C, then independently
revalidate each identity. They do not require unrelated serializations of a
TVM Map to assign identical analysis-local ordinals.
