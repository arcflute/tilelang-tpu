# Descriptor lifetimes in the RV mixed Shadow

The CPU-only experiment takes the existing static FP16 Copy/Add projection.
Ordinary lowering remains unchanged. No SDK binding, register reservation,
execution, automatic application or configuration hoist is enabled.

## Inspecting one experiment

Pass the following explicit diagnostic options to the offline lowering
fixture with the RV target and task graph explanation enabled.

```python
rv_mixed_preview = dict(
    scenario="P0", adaptive=True, credits=2, budget=256, reserved=[],
    class_limits={"tensor_dma": 1, "tensor_arithmetic": 1},
    descriptor_pool=dict(version="synthetic-load-tr-v1", registers=[11],
                         excluded=[], reserved=[], occupied=[]),
)
```

The pool names a single hypothetical local descriptor or is empty.
An exclusion, reservation or another owner makes the requested entry
unavailable. The encoding choice does not establish hardware availability.
No fields are released at issue in this experiment. Existing P0, P1 and P2
selections without the pool keep their old meanings.

Inspect the receipt matching `selected` in `control` or `attempts`. The
rebound plan associates load destinations with synthetic register numbers
by source task. The individual configuration records in `descriptor_use`
include the physical generation, logical operand, payload, storage version,
next write and wait boundary. The real diagnostic uses the source ABI.
For a renamed plan this is a fixed-number comparison. Real ownership and
implicit effects of the new binding remain unresolved.

## Allocation and independent checks

When expanding a still-open group, the beam can move the preceding load
destination to the one spare if a pending Add would otherwise overwrite it.
The alternative of closing the group stays in the search. Each placement
attempt considers at most one such choice. Readiness, live data and command
limits still apply. Ordering uses waits, cross-iteration groups, reservation
and live peak before extra descriptors, changed destinations and stable
source order. This preference has no timing model.

The verifier independently reconstructs groups, operand roles and leases.
Only a load followed by Add can share a conservative two-task group in this
subset. Two DMA operations would still share a global descriptor. A checked
binding reaches a separate V2 observation entry with registered source spans.
The ordinary and V1 interfaces retain their original register ABI. Both
descriptor definition and DMA instruction are generated from the binding.
The first-line compile denial and abstract body waits are unconditional.

The C observer compares actual calls to both original operand roles and the
selected pool. Address replay checks the serialized allocator result and
source of each slot. The staged model tracks delayed reads, return of rights,
publication and visibility separately. Program position determines the
latest generation of each register. Earlier tasks retain their independent
read and release state across waits. A directed trace can demonstrate a
specific failure without finishing a bounded breadth-first search.

## Results and limits

On two and five iterations with the options above, the CPU tests observed
seven and sixteen body markers with one and four cross-iteration pairs.
With no spare the corresponding counts were eight and twenty, all singleton.
Both use separate abstract group waits and the unchanged wrapper.
The additional register removes one explicit collision per mixed group.
The real last read of a reused descriptor, automatic dependencies, entry
counter period, resource capacities, visibility and host obligations are open.
These observations give no numerical, concurrency or performance guarantee.

See the standard-library descriptor tests and the opt-in descriptor integration
suite under `testing/python/tpu`. The latter uses the compiler-only fixture.
