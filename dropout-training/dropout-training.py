import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    x_arr = np.array(x, dtype=np.float64, copy=True)
    rand = rng.random(x_arr.shape) if rng is not None else np.random.random(x_arr.shape)

    scale = 1.0 / (1.0 - p)
    dropout_pattern = (rand >= p).astype(np.float64) * scale
    output = x_arr * dropout_pattern

    return output, dropout_pattern