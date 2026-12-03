import numpy as np


def adadelta_step(
    w: list,
    grad: list,
    E_grad_sq: list,
    E_update_sq: list,
    rho: float = 0.9,
    eps: float = 1e-6,
) -> dict:
    """
    Returns a dictionary with new_w, new_E_grad_sq, and new_E_update_sq.
    """
    w_arr = np.asarray(w, dtype=np.float64)
    g_arr = np.asarray(grad, dtype=np.float64)
    e_g_sq = np.asarray(E_grad_sq, dtype=np.float64)
    e_u_sq = np.asarray(E_update_sq, dtype=np.float64)

    # 1. Update running squared-gradient average
    new_E_grad_sq = rho * e_g_sq + (1.0 - rho) * (g_arr ** 2)

    # 2. Compute parameter change using RMS ratio
    rms_prev_update = np.sqrt(e_u_sq + eps)
    rms_grad = np.sqrt(new_E_grad_sq + eps)
    delta_w = -(rms_prev_update / rms_grad) * g_arr

    # 3. Update running squared-change average
    new_E_update_sq = rho * e_u_sq + (1.0 - rho) * (delta_w ** 2)

    # 4. Update parameters
    new_w = w_arr + delta_w

    return {
        "new_w": new_w,
        "new_E_grad_sq": new_E_grad_sq,
        "new_E_update_sq": new_E_update_sq,
    }