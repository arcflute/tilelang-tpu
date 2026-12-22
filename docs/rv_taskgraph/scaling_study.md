# Reuse, grouped quantization and scaling

These entry points are opt-in studies. They produce plans and source for inspection.
They leave automatic application and production lowering disabled.

## Values and physical operations

Track a quantized weight by both its source rectangle and its scale rectangle.
An N tile can span more than one group. Split on every group boundary in both
dimensions and round each dequantized weight to BF16 before it contributes
to a matrix operation. A wide matrix reduction may assemble many such values.
A single scale cannot describe that wider reduction. Check the actual number
of matrix operations after lowering, since unrolling a short loop preserves
its individual operations.

An output lease covers the result buffer, its region and all consumers up to
the store. A merged store must describe one contiguous M interval for the same
N extent with the original destination pitch. Verify the lane mapping for all
participant rows and issue a drain for the actual store. More slots alone do
not allow retiring an outstanding consumer.

## Scaling controls

The outer domain controls ownership. For a linear binary study the source and
destination have the same number of FP16 elements and each worker receives
complete adjacent tiles. Recompute the starts and exclusive end after native
allocation. A strong run keeps the problem fixed. A weak run keeps the work per
rank fixed. Reuse a common observation only if the artifact, data and protocol
are identical and the common point was registered before measurement.

A plan prediction is a ranking hypothesis. Separate command count, data
movement and direction, work distribution and synchronization. Hold out new
command identities. Recompute the cost after allocation. Keep ties and measure
both the cost of selecting the predicted winner and the loss from retaining
two candidates. Hold out final comparisons from training.

## Standalone causal scan

Enumerate tasks by batch, chunk and head. Validate seven input views and one
output view, including two inner guard rows in the output. The history term
reads the previous state. The scan includes the diagonal and masks future
columns. Apply the residual once. Inspect matrix transposes and reduction
updates separately. Task-loop pipelining, K-loop pipelining and an explicitly
annotated statement order are distinct implementation choices. An explicit
order requires evidence that the backend accepted its contract.

Run the CPU-only tests from the TPU test directory with
`python3 -m unittest test_rv_output_panel test_rv_grouped_panels test_rv_scan test_rv_scaling`.
No device is needed.

### Narrow reductions

When the score matrix is split along K, place each pair of operands in
independent compact local tensors. The cast reads the selected score columns
and a separate load reads the matching rows of the original input. Account
for this read in addition to the residual input. Inspect the lowered command
stream for the order of the cast, load and matrix update. Verify the two
source strides separately, even when the shape alone would permit a view.
The experimental decoder accepts a conservative subset of layouts. It does
not establish a target-wide rule for arbitrary views. Static acceptance is
insufficient to qualify any new binary for measurement.
