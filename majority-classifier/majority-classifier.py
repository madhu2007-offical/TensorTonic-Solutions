import numpy as np

def majority_classifier(y_train: list, X_test: list) -> np.ndarray:
    """
    Returns a one-dimensional NumPy array.
    """
    y = np.asarray(y_train, dtype=int)
    values, first_indices, counts = np.unique(
        y, return_index=True, return_counts=True
    )

    # Filter to labels tied for the maximum frequency
    max_count = counts.max()
    tied_mask = counts == max_count

    # Among tied labels, pick the one with the smallest first-appearance index
    majority_idx = np.argmin(first_indices[tied_mask])
    majority_label = values[tied_mask][majority_idx]

    return np.full(len(X_test), majority_label, dtype=int)