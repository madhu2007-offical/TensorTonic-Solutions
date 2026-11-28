import torch
import triton
import triton.language as tl


@triton.jit
def layernorm_backward_kernel(
    X, GAMMA, DY,
    DX, DGAMMA, DBETA,
    N: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x = tl.load(X + pid * N + cols, mask=mask, other=0.0)
    dy = tl.load(DY + pid * N + cols, mask=mask, other=0.0)
    gamma = tl.load(GAMMA + cols, mask=mask, other=0.0)

    # Recompute row mean, variance, and inverse standard deviation
    mean = tl.sum(x, axis=0) / N
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / N
    inv_std = tl.rsqrt(var + EPS)

    # Normalized input and scaled upstream gradient
    x_hat = diff * inv_std
    dy_norm = dy * gamma

    # Row-wise mean reductions
    A = tl.sum(dy_norm, axis=0) / N
    B = tl.sum(dy_norm * x_hat, axis=0) / N

    # Input gradient
    dx = inv_std * (dy_norm - A - x_hat * B)
    tl.store(DX + pid * N + cols, dx, mask=mask)

    # Accumulate parameter gradients across rows
    tl.atomic_add(DGAMMA + cols, dy * x_hat, mask=mask)
    tl.atomic_add(DBETA + cols, dy, mask=mask)


def solve(x, gamma, dy, dx, dgamma, dbeta, eps):
    M, N = x.shape

    dgamma.zero_()
    dbeta.zero_()

    BLOCK_SIZE = triton.next_power_of_2(N)

    layernorm_backward_kernel[(M,)](
        x,
        gamma,
        dy,
        dx,
        dgamma,
        dbeta,
        N=N,
        EPS=eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )