import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    T_arr = np.asarray(T, dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64)
    is_single = (pts.ndim == 1)

    # Normalize shape to (N, 3)
    pts_2d = np.atleast_2d(pts)
    n = pts_2d.shape[0]

    # Form homogeneous coordinates of shape (N, 4)
    ones = np.ones((n, 1), dtype=np.float64)
    pts_h = np.hstack((pts_2d, ones))

    # Apply transform and extract the first 3 coordinates
    transformed = (pts_h @ T_arr.T)[:, :3]

    return transformed[0] if is_single else transformed