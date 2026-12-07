import numpy as np

def zscore_standardize(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Returns population Z-scores as a NumPy array matching the shape of X.
    """
    arr = np.asarray(X, dtype=np.float64)
    
    # Compute population mean and standard deviation (ddof=0) preserving dimensions
    mean = np.mean(arr, axis=axis, keepdims=True)
    std = np.std(arr, axis=axis, ddof=0, keepdims=True)
    
    # Safely divide where std > eps, otherwise return 0.0
    safe_std = np.where(std <= eps, 1.0, std)
    z = np.where(std <= eps, 0.0, (arr - mean) / safe_std)
    
    return z