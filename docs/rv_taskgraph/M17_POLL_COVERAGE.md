# M17: pre-entry polling and command periods

Configuration hoisting remains unadmitted: outcome B, H=0. This batch changes
tests and documentation, not the production provider or native emitter.

The bounded entry review separates a host/event-related poll message, the
launch pre-call barrier, and the conditional poll inside kernel start. A message
reply can follow a skipped callback. A launch barrier can submit control work
before waiting. Neither event completion nor a function's name establishes
engine completion or the absence of later work.

For the reviewed ordinary branch, static evidence connects three classes of
control commands to submission snapshots, owned queue copies, worker execution,
completion publication and waiting/thread cleanup. Counter reset is a later,
separate effect; it does not itself empty a queue. Configuration allocation,
worker/module binding and per-thread core selection also have separate origins.
These relations narrow the proof boundary, but do not yet establish a complete
producer-and-reset invariant across the selected bootstrap-to-entry interval.
In particular, positive numeric agreement is insufficient when a snapshot and
completion belong to different command periods or omit a later producer.

The remaining task is a finite composition proof for the selected first-entry
sequence: bind the event/task branch, show which producers can advance the
selected engines before the final kernel-start poll, and establish its bypass,
descriptor and reset guards from the actual prefix. This is not a requirement
to prove that every worker is globally idle. The existing static material still
contains analysable parts of that path; no SDK conflict or impossibility of
static analysis has been established.

All three local commutation obligations remain UNKNOWN. Existing direct
configuration-capture facts retain their limited meaning and do not imply data
release. Full kernel and host validity remain unclosed; no execution, hardware
or automatic application permission is enabled.

Two small independent synthetic witnesses distinguish message acknowledgment
from completion and positive counters from matching identities and producer
coverage. They grant no SDK facts. The actual-C regression also moves a retained
wait after its consumer while preserving the call multiset and final drain;
the checker rejects the incorrect prefix after refreshing the text identity.

The guarded CPU test retains N=1/2/5/8, two-live-local scope refusal and analysis
exception fallback. R, full-wait C0 and legacy C1 each match their own sealed
literal baseline without normalization. C0 has 3/5/11/17 waits and at most one
modeled Copy in flight; this is not a global background-task bound. Native
sources did not change and no CPU rebuild, SDK build, runtime/model/device run,
device query or profiling was performed. Exact paths, extracted implementation
text, full logs and the evidence package remain private.
