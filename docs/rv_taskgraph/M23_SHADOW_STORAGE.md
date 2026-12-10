# M23: bounded shadow storage materialization

The explicit `lower(..., rv_shadow_storage=spec)` diagnostic consumes an M22
storage request and constructs a separate TIR module. It requires `runtime_only`,
`rv_taskgraph="explain"`, and disabled host/device compilation. The default is
`None`. It never replaces `CompiledArtifact.kernel_source` or the normal module.

`spec` supplies `program`, `plan`, `contract`, `context`, and `requirements` from
the existing per-candidate interface. An optional `placement` can only tighten
the memory budget or add reserved intervals. Caller proof/application flags are
rejected. The compiler rebuilds the allocation/use index from its live input,
before-address and after-address modules and rechecks the request independently.
There is no synthetic fallback.

## Actual transformation and native allocation

`rv_shadow_storage` consumes used slots and iteration-specific operand selectors.
It resolves actual Buffer/data Vars, finitely instantiates the original Copy
order, creates one canonical Allocate/DeclBuffer per used slot, and places these
owners in a common dominating scope. It does not consume the asynchronous event
order. Global accesses, overwritten writes, every consumer, and original dtype
and region arithmetic are retained. Unreferenced allocation entries create no
storage. Source identities and selectors expire after transformation; a new
index and per-instance provenance describe the shadow module.

The supported entry is one single-core CPU kernel frame, one PrimFunc, explicit
noalias, unconditional complete rank-two FP16 local Copy regions, no scratch,
and at most one static serial loop of extent 1–8. Existing finite operation,
allocation and cell budgets apply. Partial local views, dynamic shapes/loops,
ambiguous stage links, noncanonical strides/buffer attributes, allocation annotations, and unrecognized effects fail
closed. Singleton loops removed by normal lowering are linked only through
unique structural equality after constant substitution and actual Var identity.

The existing native AddressAssign exports its problem. Default allocation is
checked against **all used slots being separately reserved**, a conservative
constraint stronger than serial liveness. If the default merges slots, a small
aligned reservation uses that problem's sizes, capacity, alignment and explicit
reserved intervals. It is independently checked, then passed through the
existing native replay policy and checked again from actual allocated IR.
No address attribute is written by this Python transformation, and no candidate
first-fit number is treated as a required native address.

N=2 and the overwrite case demonstrate the distinction: default native
allocation reuses one location, while replay supplies separate storage. N=5
retains five logical definitions in two slots. Two-live-local uses two slots
without increasing the data allocation count; fan-out retains both readers.
All-slot reservation is a correctness-oriented offline representation, not an
optimal memory solution. Unknown real reserved space and command credits remain
explicit conditions.

## Separate observations and independent checks

`rv_shadow_check` reads actual original and shadow nodes, verifies ownership and
dominance, and compares finite symbolic Copy value flow, including every global
write. It imports neither the transformer nor its routing helper. This abstract
comparison supplies no asynchronous completion or visibility theorem.

Actual native attributes are checked for owner, size/padding, alignment,
capacity and slot separation. The existing C observer parses native-generated
metadata, descriptors, issues and waits. The new relation check preserves
descriptor/issue order and parameters and requires helpers and the entry wrapper
outside the kernel body to stay byte-identical. The only added C text is an
unconditional `#error` guard at the observation envelope boundary.

The returned `shadow_storage` includes serialized before/after IR, provenance,
native problem/default/replay observations, independent checks, guarded C, new
analysis/index, and a separately rebound copy of the source candidate. Source
logical identities stay source identities; measured native geometry and the
new IR/C receipts are recorded explicitly. Conservative native envelopes are
not promoted to exact geometry. The asynchronous candidate is revalidated in
its original domain and is never applied. A real UNKNOWN control can still
receive this storage-only observation without gaining target rights.

| Conclusion | Scope |
|---|---|
| Request consistency | Current program/candidate/index and all consumers |
| Shadow storage/value check | Finite Copy routing and lexical ownership |
| Native reservation check | Actual compiler geometry and explicit offline limits |
| C observation | Actual generated text and preserved original order |
| Asynchronous/real semantics | Separately UNKNOWN or synthetic-only |
| Execution/board/automatic application | Always disabled |

Ordinary R has its existing wrapper wait only. It is not the per-operation-wait
C0 control. No C0/C1 model contract is transferred to the new storage form.
H remains absent. The guarded shadow text is not a runnable candidate.

## Validation and next unit

The compiler-only integration test covers N=1/2/5/8, two-live-local, fan-out and
overwrite; actual TIR/address/C mutations; low-budget and exception recovery;
freshly rebound bad C; output immutability; and independent checks with the
transformer disabled. Existing M21/M22 and independent literal R/C0/C1
regressions remain unchanged. No C++ source, compiler library, SDK or runtime is
modified or built.

The next bounded unit is an explicit shadow event-order consumer over these
materialized slots, initially in the existing synthetic test domain. It must
consume the validated public event plan, preserve reaching definitions and
metadata dependencies, and independently recover the resulting actual order.
Real admission still needs applicable completion, visibility, configuration
capture, implicit-effect, resource and ownership contracts. H is not a universal
prerequisite. This batch does not start that order transformation.
