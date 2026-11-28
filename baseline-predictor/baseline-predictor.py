def baseline_predict(ratings_matrix: list, target_pairs: list) -> list:
    """
    Returns the baseline predictions for the requested user-item pairs.
    """
    if not ratings_matrix or not target_pairs:
        return []

    num_users = len(ratings_matrix)
    num_items = len(ratings_matrix[0])

    total_sum = 0.0
    total_count = 0

    user_sums = [0.0] * num_users
    user_counts = [0] * num_users
    item_sums = [0.0] * num_items
    item_counts = [0] * num_items

    for u, row in enumerate(ratings_matrix):
        for i, rating in enumerate(row):
            if rating != 0:
                total_sum += rating
                total_count += 1
                user_sums[u] += rating
                user_counts[u] += 1
                item_sums[i] += rating
                item_counts[i] += 1

    mu = total_sum / total_count

    user_biases = [
        (user_sums[u] / user_counts[u] - mu) if user_counts[u] > 0 else 0.0
        for u in range(num_users)
    ]
    item_biases = [
        (item_sums[i] / item_counts[i] - mu) if item_counts[i] > 0 else 0.0
        for i in range(num_items)
    ]

    return [
        round(mu + user_biases[u] + item_biases[i], 6)
        for u, i in target_pairs
    ]