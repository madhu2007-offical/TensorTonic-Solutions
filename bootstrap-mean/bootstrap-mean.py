import numpy as np


def bootstrap_mean(
    x: list, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 0
) -> dict:
  """
    Returns a dictionary with bootstrap_mean, lower, and upper.
    """
  arr = np.asarray(x, dtype=np.float64)
  n = arr.shape[0]
  rng = np.random.default_rng(seed)

  indices = rng.integers(0, n, size=(n_bootstrap, n))
  boot_means = arr[indices].mean(axis=1)

  alpha = (1.0 - ci) / 2.0
  lower, upper = np.quantile(boot_means, [alpha, 1.0 - alpha])

  return {
      "bootstrap_mean": float(boot_means.mean()),
      "lower": float(lower),
      "upper": float(upper),
  }