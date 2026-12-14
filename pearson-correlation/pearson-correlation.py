import numpy as np

def pearson_correlation(X: list) -> np.ndarray:
    """
    Returns the correlation matrix as a NumPy array.
    """
    arr = np.asarray(X, dtype=np.float64)
    n = arr.shape[0]

    # Center each feature (column) by subtracting its mean
    centered = arr - np.mean(arr, axis=0, keepdims=True)

    # Sample covariance matrix (shape: D x D)
    cov = (centered.T @ centered) / (n - 1)

    # Feature standard deviations (shape: D,)
    std = np.sqrt(np.diag(cov))

    # Outer product of standard deviations (shape: D x D)
    denom = np.outer(std, std)

    # Divide covariance by outer product of stds; zero variance -> NaN
    with np.errstate(divide='ignore', invalid='ignore'):
        corr = cov / denom

    # Explicitly ensure NaN where either feature has zero variance
    zero_var = std == 0
    if np.any(zero_var):
        corr[zero_var, :] = np.nan
        corr[:, zero_var] = np.nan

    return corr