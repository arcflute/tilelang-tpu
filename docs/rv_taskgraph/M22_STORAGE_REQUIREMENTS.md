# M22: finite storage implementation requirements

The existing `explain` / `async_bounded` / `describe` diagnostic combination now
connects each candidate's used local bindings to actual TIR allocation and
operand nodes. It produces a request for a future IR transformation. It does
not allocate storage, redirect an access, reorder events, or change generated C.

## Compiler interface

`tpu_rv_effects.explain` extracts `allocation_use_index` from the actual input,
before-address and after-address modules. The index joins Buffer/data Vars by
TVM object identity within the compilation, and joins passes only when the
semantic call and data Var have a unique match. Display names are labels.
Ambiguous matches have no name-based fallback.

Each serialized site carries a function, stage, allocation selector, call/region/
BufferLoad selector and finite loop-instance bindings. Selectors are relative
to the exact serialized module digest; they are not stable across arbitrary
passes. `resolve_storage_site(module, index, stage, site)` resolves the actual
node, checks the module identity and checks the allocation/operand data Var
relationship. It is a read-only primitive for a future consumer.

`rv_backend_mapping.describe_candidates(..., ir_index=...)` adds two fields per
candidate while preserving the original plan/mapping/C checks:

| Field | Meaning |
|---|---|
| `storage_requirements` | Used bindings, slots, precise Copy definitions/consumers and future use selectors |
| `storage_requirements_check` | Independent request consistency, separate from candidate plan admission |

The real compiler entry supplies its own index. Explicit synthetic tests must
supply their unchanged real source and that source's index; the projection and
all changed fields remain recorded. There is no synthetic fallback.

## What a future transform consumes

A slot identifies an input allocation family and the candidate's hypothetical
geometry. A version number alone is not a slot or an Allocate. Reused slots
list all their binding IDs, values and use IDs. Allocation entries not referenced
by any issue operand remain in `unused_local_entries` and create no request.

For each local write, the request records the defining task/operand, every
actual consumer and their iteration-specific TIR locations. Full-region Copy
flow kills an old definition at an overwrite. External input reads remain in
the source program; they do not become local produced values. The producer
uses the existing whole-region flow. The independent checker uses the existing
cell-history interpreter, not `logical_values` or the producer's flow function.

Allocation templates retain shape, dtype, scope and all three lexical stages.
Observed native metadata retains alignment, lane/bank/layout and conservative
envelope information. Candidate geometry is kept separately; proposed addresses
are not fixed requirements on a future allocator. A new address requires new
binding and plan validation after native allocation.

Each use requests one of:

- `PRESERVE_ORIGINAL_USE` when its original geometry and logical scope suffice;
- `RESOLVE_SCOPE_AND_REBIND` when logical retention crosses a lowered loop;
- `BIND_UNMATERIALIZED_SLOT` when the requested storage is absent.

These are implementation requests, not performed actions. An existing template
does not prove the candidate schedule is implemented. The original input
allocation can be outside a loop while the lowered Allocate is inside it.
The request retains both locations and the minimum loops to outlive; adding
another Allocate inside the original body does not satisfy cross-iteration use.
Placement remains unselected and must dominate the listed uses.

Logical retention, simultaneous values and asynchronous occupancy are separate.
Every local use retains candidate covering waits and the specific required
rights. Last consumer issue is not source release. Minimum logical scope may
need extension until asynchronous reads/writes are released. Missing real
completion, visibility, configuration, effects and resource rights remain
UNKNOWN; separated data buffers do not supply those rights.

## Scope, checking and results

The interface is bounded by the existing candidate limits and supports one
PrimFunc, unconditional full-region two-dimensional FP16 local Copy accesses,
finite loops, explicit noalias and uniquely linked stages. Partial local views,
unknown aliases, conditional allocations and ambiguous stage links return an
unsupported/UNKNOWN request without pseudo-precise definitions.

The checker validates input identities, used/unused partitions, native ownership,
stage templates, consumer coverage, slot assignments, retention and release
conditions. Definite violations take priority over UNKNOWN. It rejects invented
allocation/proof fields. Hash receipts detect stale bundles; semantic checks
still run after a test deliberately refreshes receipts. No receipt authenticates
arbitrary caller-supplied IR facts: the compiler constructs the index from live
nodes, and a later consumer must resolve it against its actual module.

Five freshly compiled cases include the four main cases and an overwrite
regression. With explicit synthetic capture/resource assumptions, N=2 requires
two slots and leaves one old entry unused; N=5 uses two slots for five values
and leaves two old entries unused. Two live locals use their two native
allocation templates without new data storage. Fan-out retains both consumers.
An overwritten value has no later consumer, but its in-flight write still has
release obligations. Real controls remain UNKNOWN despite matching request
structure. Synthetic plans remain synthetic.

Validation includes 34 storage/identity/fallback checks, 82 existing unit methods,
the M21 integration regressions and twelve independent literal R/C0/C1 baseline
comparisons. Saved-input replay uses packaged Python sources and the standard
library, without TVM or SDK binaries. Review corrected a report dictionary alias
that made in-memory and JSON-roundtripped mutation diagnostics differ.

IR application and H remain zero. Native builds, SDK compilation/linking,
runtime/model/device execution, queries and profiling are zero. This is a
consumable compiler interface, not asynchronous kernel lowering or acceleration.

## Next bounded unit

Materialize storage for the N=2 Copy case in an isolated shadow IR at the
before-address boundary, using these selectors and scope requirements. Resolve
the allocation lifetime and per-iteration binding explicitly; preserve serial
issue/wait order initially. Re-run native allocation and independent plan/C
checks against the resulting addresses. An address proposal cannot be reused as
proof of the allocator's result. Keep that work separate from actual asynchronous
application, which still needs the outstanding target contracts. H is not a
prerequisite. This batch does not start materialization.
