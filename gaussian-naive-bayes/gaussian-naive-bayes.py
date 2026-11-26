import math

def gaussian_naive_bayes(X_train: list, y_train: list, X_test: list) -> list:
    classes = sorted(set(y_train))
    n = len(y_train)
    epsilon = 1e-9

    stats = {}

    # Calculate prior, mean, and variance for each class
    for c in classes:
        X_c = [X_train[i] for i in range(n) if y_train[i] == c]
        count = len(X_c)

        means = []
        variances = []

        for j in range(len(X_train[0])):
            values = [row[j] for row in X_c]

            mean = sum(values) / count
            variance = sum((x - mean) ** 2 for x in values) / count

            means.append(mean)
            variances.append(variance + epsilon)

        stats[c] = (math.log(count / n), means, variances)

    predictions = []

    # Predict each test sample
    for x in X_test:
        best_class = None
        best_score = float('-inf')

        for c in classes:
            log_prior, means, variances = stats[c]
            score = log_prior

            for j in range(len(x)):
                variance = variances[j]
                mean = means[j]

                score += -0.5 * math.log(2 * math.pi * variance)
                score -= (x[j] - mean) ** 2 / (2 * variance)

            if score > best_score:
                best_score = score
                best_class = c

        predictions.append(int(best_class))

    return predictions