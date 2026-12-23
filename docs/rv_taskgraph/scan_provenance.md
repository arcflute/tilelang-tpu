# Verifying operands in the scan study

The experimental decoder handles unrolled, dense, task-major paths with a
64-row score matrix. It does not grant permission to launch a kernel.

## Recovering the coefficient

Follow the seven input regions for one task. Check the history product,
state decay, causal score construction, and the final full-width product.
Recover the score address from this write. The upper suffix of row i has
63 − i FP32 values, starting at column i + 1. Check all 63 nonempty
suffixes against the same generation and the physical lane of the row.
An address difference between consecutive consumers cannot establish the
origin of the first slice.

Within this layout a compact cast for column j reads the verified base plus
4j per lane. A separate dense FP16 X load uses the original task offset
plus 128j bytes. Check alignment, live intervals, the actual input and
output of each cast, overwrite before accumulation, arithmetic modes, and
the residual and final store. A whole-width operation can read the initial
X tile if its lifetime reaches the matrix operation.

For an independent artifact check, match the SSA producer, subviews,
allocated offsets and live slot sizes with the generated source and each
reachable instruction path. Bind the input source and disassembled writes
against independently frozen identities. A new placement needs new
allocation evidence. The optional score reservation varies the allocation
while retaining the valid shape. Reject alternate unverified layouts.

## CPU diagnostic

Use identity coefficients and identity X for one task. For another task,
scale the coefficients by three and X by two, shift each 16-column block
of X by one, and keep the identity diagonal causal. Zero the history and
residual for this diagnostic. Counts at the block markers identify
unordered pairs with repetitions. Verify the rest of the output and both
layers of guards too. Run a separate asymmetric dense case to exercise
the causal mask, history and residual. Product multiplicities cannot
establish hardware execution order.

## Static comparison controls

The row scaling helper holds the panel, reduction and cache policy fixed
while deriving full or per-rank sizes. Require a complete cluster in every
partition. For a native NT assignment spanning the full domain, rebuilding
a different rank grid must preserve global loop extents, local operations,
operand slots and output leases. An independent consumer still needs to
check each final rank, all addresses and every store fence. Count actual
loads and logical bytes separately from command writes. A static count
alone supplies no latency estimate.
