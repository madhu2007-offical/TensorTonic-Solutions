import numpy as np


def matrix_normalization(
    matrix: list, axis=None, norm_type: str = "l2"
) -> np.ndarray:
  """
    Returns a NumPy array with the same shape as matrix.
    """
  arr = np.asarray(matrix, dtype=float)

  if norm_type == "l1":
    norms = np.sum(np.abs(arr), axis=axis, keepdims=True)
  elif norm_type == "l2":
    norms = np.sqrt(np.sum(arr**2, axis=axis, keepdims=True))
  elif norm_type == "max":
    norms = np.max(np.abs(arr), axis=axis, keepdims=True)
  else:
    raise ValueError(
        f"Unsupported norm_type '{norm_type}'. Choose 'l1', 'l2', or 'max'."
    )

  # Avoid division by zero: zero-norm slices divide by 1 and remain 0
  safe_norms = np.where(norms == 0, 1.0, norms)
  return arr / safe_norms