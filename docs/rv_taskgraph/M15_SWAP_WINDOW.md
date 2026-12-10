# Configuration hoist: observers in the exchange window

M15 retains outcome B and H=0. No provider was widened, no native hoist emitter
was enabled, and ordinary compilation is unchanged. The analysis proposal is
not a generated candidate. The remaining obligation concerns the transitive
footprint of work permitted during the wait; exported registration interfaces
alone are no longer treated as a reason to block every exchange.

The reviewed command-storage refresh is not pure: it binds retained pointers,
can append to and reallocate vectors, and can install storage decorators.
Constructor, member and lookup relationships distinguish that storage graph
from the execution-engine graph used by waits. A returned storage call is no
longer running, but the decorators and pointers it installed still exist. Their
presence does not establish either an active observer or harmlessness.

The interval review starts after the load issue returns and ends before the
store issue begins. It separately tracks direct configuration accesses, wait
snapshots, queued command bytes, execution objects and translated model-memory
accesses. The direct wait snapshot and the represented descriptor writes have
separate fields. Copying a command descriptor does not copy its tensor data.
Neither observation grants source reuse before the retained data wait.

This narrows the earlier registration question. It does not yet establish a
complete footprint for all auxiliary work admitted by the existing open-model
context. Some command-dispatch branches and their indirect data accesses remain
outside the reviewed closure. No new empty-queue assumption is introduced, and
no observed conflicting execution is claimed. The private handoff identifies
concrete dispatch sites and the next bounded static checks; it does not require
an inventory of every public setter or all hardware documentation.

The three complete exchange obligations remain UNKNOWN. Partial object and
field relations do not constitute a new admission provider. Kernel semantics,
host handoff, board permission and automatic application retain their separate
unproved/closed states. No SDK compilation, runtime or model/device execution
was performed, and there is no performance conclusion.

Tests distinguish a completed registration call from a retained observer using
an independent finite synthetic trace model. A retained aliasing read can break
commutation even though registration has returned; an inactive observer or an
independent snapshot need not do so. These are mechanism tests, not facts about
an SDK. Freshly rebound unsupported search/purity claims cannot admit real IR,
and an extra observer call in altered C is rejected by actual-text checking.

N=1/2/5/8 real Copy cases retain the separate literal R, full-wait C0 and old C1
controls. C0 keeps 3/5/11/17 waits and one planned in-flight command. No H is
counted, emitted or executed. No compiler-native code changed, so no rebuild is
needed. Only relevant offline regression tests are run.
