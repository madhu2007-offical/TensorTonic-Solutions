import numpy as np

def clip_gradients(g: list, max_norm: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as g.
    """
    g_arr = np.asarray(g, dtype=float)
    global_norm = np.linalg.norm(g_arr)
    
    if global_norm > max_norm:
        return g_arr * (max_norm / global_norm)
    
    return g_arr