import numpy as np


def percentiles(x: list, q: list) -> np.ndarray:
    """
    Returns a NumPy array of percentiles.
    """
    arr = np.sort(np.asarray(x, dtype=float))
    q_arr = np.asarray(q, dtype=float)
    n = arr.shape[0]

    r = (q_arr / 100.0) * (n - 1)
    l = np.floor(r).astype(int)
    u = np.ceil(r).astype(int)
    w = r - l

    return (1.0 - w) * arr[l] + w * arr[u]