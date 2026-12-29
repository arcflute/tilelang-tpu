# Finite engine windows

This experimental path operates on the panel graph after output leases have
joined adjacent stores. It keeps the ordinary emission policy as the default.
Neither a successful placement nor a cost estimate enables execution.

## Scheduling

Use `rv_stream_engine.explore` with an explicit tile set and service scenarios.
The procedure evaluates a bounded set of partitions, panel sizes, placement
rules and windows. A truncated enumeration covers only the observed prefix.
Run the selected options through the corresponding native or typed lowering,
then call `evaluate` with those newly placed graphs. The physical capacity
and reservation constraints come from the allocator. The optional capacity
argument to exploration is only an early rejection filter.

* A native head window carries the next iteration's first matrix result over
  the current epilogue. Two alternating head accumulators protect that value.
  Early input preparation uses independent weight storage and descriptors.
  The late case still needs its operand before the carried matrix. In steady
  state reuse must wait for the older readers. Inspect the emitted sequence
  when comparing this alternative with a non-carried schedule.
* A typed preparation window separately positions fetch and dequantization.
  The next input may be fetched between matrix issues. Preparation before
  writeback still follows the last matrix consumer. The backend decides
  final placement and may change order. Recheck the linked form.
* A separate two-slice reduction option advances the second weight load
  between first-slice products. Accumulation follows the original reduction
  order and the epilogue consumes only completed accumulators.
* The isolated diagnostic generator emits observable copies, resident
  matrix chains and permutations of independent work. Its shapes and write
  sets differ from those of normal operators.

## Evidence and estimates

`task_graph` expands each rank, retaining its traversal epoch, iteration,
absolute box and template. It separates configuration, data and wait events,
retains producer and reader identities, and records anti-dependencies and
output dependencies on overlapping local intervals. Explicit waits provide
conservative completion boundaries where available. A missing release remains
unknown. A front-end issue or modelled completion cannot authorize reuse.

`simulate` applies explicit rates and resource assumptions. Toggle shared
transfer service, duplex traffic, fused compute queues, conservative prefixes,
and descriptor constraints to test hypotheses. Results include front-end issue,
service windows, waiting, service per turn and finite reuse intervals. Supply
linked counts only after checking operation order and matching configuration
and waits for each data issue. Backend-controlled waits may remain unknown.

`nominate` ranks by worst relative loss across the supplied scenarios.
Canonical structural keys break ties. Final deduplication still needs the
actual reachable instructions, their operands and scalar control flow.

Run the isolated CPU tests in `test_rv_engine_timeline.py` and
`test_rv_observable_probe.py` alongside the legacy panel tests. They cover
prologue and drain, multiple traversals, panel reuse, reduction order,
bounded nomination and independent output coverage.
