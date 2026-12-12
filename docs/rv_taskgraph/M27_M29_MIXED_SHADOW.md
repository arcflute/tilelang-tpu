# Bounded mixed RV Shadow preview

The compiler can now arrange independent DMA and arithmetic operations from
different loop iterations in the same abstract issue group. The input is a
single-core, explicitly non-aliasing, static full-tile FP16 Copy/Add program.
The ordinary artifact retains its original IR and C. This experiment makes
no claim about device concurrency, numerical execution or speed.

## Opt in

In the compiler-only environment, call the existing lowering API with an
explicit synthetic scenario and resource limits.

```python
result = lower(
    func, target="tpu -mcpu=bm1690e -tpu-programming-model=rv",
    runtime_only=True, runtime_mode="cmodel", rv_taskgraph="explain",
    rv_mixed_preview=dict(scenario="P1", budget=256, credits=2, reserved=[]),
)
experiment = result.rv_analysis["mixed_preview"]
```

Here the runtime mode is target metadata only. The option defaults to
`None`. Only an offline explain invocation without host or device build is
eligible. The new native outlet returns text beginning with an unconditional
`#error`. It uses abstract full-prefix wait markers in the body and retains
the ABI wrapper. The Copy-only conditional model wait and private-build permit
remain separate. No Shadow text replaces `kernel_source`.

## Source and rights

The experiment retains the real program, its dependencies and its unknown
contract. The projection explicitly records its changed scope, complete-effect,
non-alias, lane precision, resource and wait assumptions. Actual rebinding
restores conservative lane envelopes. Program, contract, context and plan
identities travel with each candidate.

| Scenario | Synthetic configuration reuse |
| --- | --- |
| P0 | Hold configuration through completion at the group wait. |
| P1 | Only source-bound DMA operations with the complete field rule release configuration on issue return. |
| P2 | Assume whole-configuration capture at issue for sensitivity testing. |

P1 keeps the aggregate capture flag false. Loads configure GR32 and TR9,
stores TR8 and GR32. Add uses TR8, TR9, TR10, saturation and rounding. Two
different output slots can permit store then Add in one P1 group. Reversing
that pair can overwrite TR8 while Add still holds it. A single output slot
can also violate the data lease in the forward direction. Capture grants no
source release, destination reuse, visibility or credit by itself.

## What gets checked

* Source selectors bind whole argument tuples by Var identity. Loads and
  stores use read/write operands. Add uses destination, left, right in
  write/read/read order. The independent checker resolves all inputs before
  writing. Per-element symbols retain ordered FP16 additions, individual
  rounding and saturation boundaries, all consumers and observable stores.
* The per-operation reference and both original heuristics retain their
  existing three-entry interface. A separate beam explores available
  tasks, slots and optional group ends at each issue depth. Defaults are
  width 6 and 4096 additional placement attempts. The maximums are 32
  tasks, 128 events, 16 materialized slots, two versions per family and two
  outstanding tasks, subject to tighter supplied limits. Pruning is heuristic.
* Each complete proposal goes through plan, event and mapping checks.
  Equivalent complete schedules are collapsed for selection. The offline
  preference is fewer body waits, more cross-iteration mixed groups, lower
  aligned reservation, lower live union, then stable source order and versions.
  The report retains Pareto membership, the control and rejected rows.
* `budget` bounds live bytes per lane. `placement_budget` can tighten the
  independent slot sum. `reserved` gives excluded half-open intervals.
  `predict=False` disables the reservation estimate only. Each materialized
  candidate still uses native problem export, default assignment and, when
  needed, checked replay. Both the original-order and reordered IR are checked.
  The highest end address measures span including holes.
* At most four ranked candidates plus the control enter materialization.
  A verified hard reservation failure can advance to the next candidate.
  Inconsistent receipts, semantic errors and compiler failures stop selection.
  Search limits and failed previews leave ordinary C intact.
* The final observer checks the actual grouped calls, register arguments,
  strides, metadata, layouts, addresses, wait positions and wrapper against
  the source and rebound plan. The real plan probe receives no synthetic
  rights. The M26 counter-period question remains open.

## Reproducing the offline checks

`test_rv_mixed.py` uses the standard library. Under the same isolated
compiler-only bootstrap as M26, `test_rv_mixed_integration.py` runs the matrix
by default. Set `RV_MIXED_TEST_SET` to `boundary` or `negative` for the
placement and failure paths. Those tests require the CPU library containing
the mixed Shadow outlet. Never build or run the generated kernel text.

For the measured five-iteration fixture, the P1 live-only search ranked a
five-slot plan first. Its peak union was 256 bytes per lane, while native
slot sizes required 320. The next plan retained four cross-iteration mixed
groups with 11 body markers and 256 reserved bytes. At 192 bytes the
selected plan used 15 markers and no mixed group. These are bounded
structural observations for these inputs.
