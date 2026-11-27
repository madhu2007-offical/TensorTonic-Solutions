import math


def compute_monitoring_metrics(system_type: str, y_true: list, y_pred: list) -> dict:
    """
    Returns a dictionary of metrics.
    """
    n = len(y_true)

    if system_type == "classification":
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
        tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

        accuracy = (tp + tn) / n if n > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2.0 * precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return {
            "accuracy": round(accuracy, 6),
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
        }

    elif system_type == "regression":
        mae = sum(abs(yt - yp) for yt, yp in zip(y_true, y_pred)) / n
        rmse = math.sqrt(sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_pred)) / n)

        return {
            "mae": round(mae, 6),
            "rmse": round(rmse, 6),
        }

    elif system_type == "ranking":
        # Python's Timsort is stable, preserving original index order on ties
        ranked = sorted(
            zip(y_pred, y_true), key=lambda pair: pair[0], reverse=True
        )
        top_3_relevant = sum(1 for _, yt in ranked[:3] if yt == 1)
        total_relevant = sum(1 for yt in y_true if yt == 1)

        precision_at_3 = top_3_relevant / 3.0
        recall_at_3 = top_3_relevant / total_relevant if total_relevant > 0 else 0.0

        return {
            "precision_at_3": round(precision_at_3, 6),
            "recall_at_3": round(recall_at_3, 6),
        }

    raise ValueError(f"Unsupported system_type: {system_type}")