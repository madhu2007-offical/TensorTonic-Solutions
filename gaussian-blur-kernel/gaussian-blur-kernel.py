import math


def gaussian_kernel(size: int, sigma: float) -> list:
    """
    Returns a square two-dimensional list.
    """
    center = size // 2
    two_sigma_sq = 2.0 * (sigma ** 2)

    kernel = []
    total = 0.0

    for row in range(size):
        y = row - center
        kernel_row = []
        for col in range(size):
            x = col - center
            weight = math.exp(-(x * x + y * y) / two_sigma_sq)
            kernel_row.append(weight)
            total += weight
        kernel.append(kernel_row)

    return [[weight / total for weight in kernel_row] for kernel_row in kernel]