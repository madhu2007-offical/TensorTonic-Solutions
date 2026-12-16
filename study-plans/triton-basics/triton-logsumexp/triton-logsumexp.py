import torch
import triton
import triton.language as tl


@triton.jit
def logsumexp_kernel(x_ptr, out_ptr, x_row_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    # Each program handles one row
    row_idx = tl.program_id(0)
    row_start_ptr = x_ptr + row_idx * x_row_stride

    # Column offsets and boundary mask
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    # Load row into registers; pad out-of-bounds lanes with -inf
    row = tl.load(row_start_ptr + col_offsets, mask=mask, other=-float("inf"))

    # Compute row-wise maximum
    row_max = tl.max(row, axis=0)

    # Subtract row_max before exponentiating (padded -inf lanes become exp(-inf) = 0)
    numerator = tl.exp(row - row_max)
    sum_exp = tl.sum(numerator, axis=0)

    # Final stable LogSumExp
    lse = row_max + tl.log(sum_exp)

    # Write scalar output for this row
    tl.store(out_ptr + row_idx, lse)


def solve(x: torch.Tensor, out: torch.Tensor) -> None:
    """Launch logsumexp_kernel with one program per row."""
    M, N = x.shape
    BLOCK_SIZE = triton.next_power_of_2(N)
    grid = (M,)
    logsumexp_kernel[grid](
        x, out, x.stride(0), N, BLOCK_SIZE=BLOCK_SIZE,
    )