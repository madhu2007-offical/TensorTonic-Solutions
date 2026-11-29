import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    arr = np.asarray(A)
    n, m = arr.shape
    transposed = np.empty((m, n), dtype=arr.dtype)

    for j in range(m):
        transposed[j] = arr[:, j]

    return transposed