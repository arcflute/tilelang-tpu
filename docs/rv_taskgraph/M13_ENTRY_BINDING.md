# Configuration hoist: entry and dynamic-dispatch boundary

M13 retains outcome B. The existing configuration-hoist analysis remains
non-executable; no native hoisted text H is emitted. The three complete
commutation obligations retain UNKNOWN. This is not evidence of a conflicting
Copy execution, nor a proof that the exchange is safe.

The static review now relates the recorded host harness and generated kernel to
the scalar loader's symbol lookup, initializer and launch callback. The reviewed
initializer accepts a persistent worker pointer slot: it allocates on a null
slot and reuses the pointee otherwise. A thread-local slot is therefore not the
whole ownership story. The loader/launch segment is resolved conditionally on
the recorded library selection; the host-to-worker bootstrap and registration
bridge is not yet a complete static binding. A library present in a historical
mapping record does not prove which callback or initialization path ran.

Constructor and relocation evidence resolves a finite set of remapping and
command-storage targets. Ordinary command storage copies encoded words and ID
state, not tensor data. Conditional storage decorators can use externally
registered buffers. Their existence neither proves that such a branch was
selected nor permits treating every virtual call as arbitrary. Calls that have
already returned are not in-flight observers unless they leave reachable state
or work behind.

Core/chip memory getters and the continuous-memory setup now connect the
inspected mappings to owned backing allocations. Shared-pointer cleanup is
analyzed against the retained chip/core/engine owners: with those owners alive,
dropping a temporary wait reference is not the last release. These conditional
relations narrow the unknowns; they do not replace proof of the actual entry's
owner lifetime, all initialization effects or relevant external registrations.
An initialization control bit also selects a dependency-generation branch, so
the generic history-table branch must not be assumed to execute unconditionally.

No provider rights, observation-domain exclusions, event rules or compiler
implementation change in this batch. Private evidence records the exact
identities, call sites, finite targets, unresolved bridge and minimal additional
material required. The next step is that bridge and registration closure, not a
new scheduler, runtime experiment or another generic ownership framework.

The real-IR integration test adds freshly rebound, deliberately unreviewed
claims about dynamic-target subsets, worker-pointee ownership and dependency
writers. They cannot grant native lowering. An explicit wrong reaching
configuration remains INVALID even with unresolved entry obligations. These
fixtures test admission boundaries; they are not SDK facts.

Copy N=1,2,5,8 continues through the actual IR/address/C path. R, the complete-
wait control C0 and the legacy tail-elided C1 are compared against three separate
literal baselines. C0 retains 3/5/11/17 waits and one in-flight command in the
serial plan; C1 is never composed with this analysis. Full-kernel semantics are
UNKNOWN, host obligations UNPROVEN, and board/execution/automatic application
remain closed. There is no new model entry or budget.
