# Scheduling with finite queues

The queue model estimates the consequences of accepted work that has yet to
start, publish a result or return an admission credit. An issue sequence can
be legal and still stall at a full queue. This path is opt-in.

## Reproduce the first different decision

From the checkout root run

```sh
python3 -IBS testing/python/tpu/rv_queue_demo.py --depth 2
python3 -IBS testing/python/tpu/rv_queue_demo.py --depth 2 --fraction 0.2
```

The input has eight ordered loads and one independent matrix operation.
With the default unit service fractions, inserting the matrix at zero-based
position 3 avoids a later stall. With both engines progressing at one fifth
of their rates while active together, insertion moves to position 8.
The numbers are abstract assumptions. Add `--trace` to inspect the
retained prefixes. An empty pool has no winning order.

## Choose an order and verify it

1. Construct the legal graph from the panel lowering. Model each rank
   separately. Keep exact data versions, physical subintervals, configuration
   generations, final consumers and required waits. The scheduling API takes
   the allowed orderings as input. It cannot prove instruction legality.
2. Call `rv_stream_queue.schedule` on a small movable window. For a panel
   template with a limited set of legal cuts, pass the complete variants to
   `rv_stream_queue_panels.choose_window`. This variant searches the prefix
   tree with lookahead over each branch's complete legal continuations.
   Equal prefixes retain separate continuations, including outstanding
   queues and resource histories. Inspect the decision log at the first
   divergence. Keep bounds and rejected proposals with the result.
3. Score the same complete order under every profile. For each profile
   compute the relative excess over the best cost in the comparison set.
   Rank by mean excess plus maximum excess. The cost vector and a canonical
   digest give deterministic tie breaking. A bounded prefix may miss the
   optimum, especially when the input pool itself was truncated.
4. Supply a lowering and validation callback to `rebind`. Check actual
   allocation, every reader and the exit boundary, then rescore the
   resulting graphs. Keep the unmodified fallback. Compare operands, waits
   and scalar control on the reachable paths of both linked targets.
   A backend may reorder preparation or collapse two proposals.
5. Keep training, parameter selection, holdout and final samples separate.
   Use `replay` to inspect the predicted accept, start, finish, publish
   and credit return times. Report indistinguishable assumptions together.
   A simulated stall does not authorize a delay instruction or a change
   to memory lifetimes. A returned credit cannot prove a value is safe
   to overwrite.

## Supported experiments

The typed lowering can separate raw weight reads, scale reads and preparation
within a verified consumer window. Each dequantized weight must be rounded
before use. The fused path can start a completed block's epilogue at a
specified matrix boundary. The accumulator must contain the full reduction.
For native comparisons keep the same placement, register rotation, store
coverage and synchronization when attributing a difference to an issue cut.
Use the explicit test paths only. Automatic deployment remains disabled.
