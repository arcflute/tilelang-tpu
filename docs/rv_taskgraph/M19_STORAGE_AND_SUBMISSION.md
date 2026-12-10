# M19: storage, checking and actual submission

Outcome B: configuration hoisting remains unadmitted, with no native H output.
Production providers, native code and existing output rules are unchanged.

A reported defect in the private finite composition checker was reproduced:
reversing two declared submission IDs could still pass because the wait used
their numerical maximum. The repaired checker follows event order, requires
strictly increasing IDs in its finite no-wrap domain, and matches the wait to
the last declared submission. Coverage of earlier work separately requires an
ordered completion relation. Front-end ownership, core, engine, port and period
bindings remain required. The result also binds the checker source identity.
This is a private proof-composition repair, not an SDK execution defect.

Static review distinguished command encoding, checking, storage and queue
submission. The reviewed environment gate has different presence and numeric
value tests; the recorded entry selects the enabled submission branch. The two
reviewed DMA control encodings reach a normal-return checker leaf, without
assuming that checking is disabled or that every checker path has no effects.

The storage-context creation, reuse and reconstruction branches are now more
precisely separated. Ordinary storage copies encoding and finite ID fields;
conditional registered-output paths can append to vectors, change their
metadata and reallocate storage. A command-length query also reaches an
execution-engine method, but is not itself a queue submission. These findings
do not establish the lifetime or non-aliasing of every registered destination.

The remaining finite boundary is the actual first-entry binding of the selected
storage generation and its registered destinations. That relationship must
preserve the configuration object's guards and command targets before the
producer/wait/reset argument can be instantiated. The current load and wait,
configuration read-modify-write fields and iteration preservation still need
their own local argument. No global-idleness premise was added, and no conflict
in the selected SDK execution was established.

All three commutation obligations remain UNKNOWN. H generation, execution,
board use and automatic application remain disabled. A consistent conditional
worksheet or a caller-supplied claim cannot grant real provider authority.

Validation: the final private checker passed 22 test methods after retaining
the failing reproduction and review revisions. Production sources and compiler
identities are unchanged, so the prior 17 unit methods and four real IR/C cases
were reused after identity verification. Twelve literal comparisons were
rechecked: R, full-wait C0 and legacy C1 each against its own sealed baseline.
C0 retains 3/5/11/17 waits and one modeled Copy in flight. No new IR/C candidate,
CPU rebuild, SDK build, runtime initialization, model/device execution, device
query or profiling was performed. Raw evidence, private tooling and logs stay
outside the public repository.
