import numpy as np

def mc_policy_evaluation(episodes: list, gamma: float, n_states: int) -> np.ndarray:
    """
    Returns the state values as a NumPy array.
    """
    returns_sum = np.zeros(n_states, dtype=np.float64)
    returns_count = np.zeros(n_states, dtype=np.int64)

    for episode in episodes:
        # Record the earliest occurrence index for each state in this episode
        first_visit = {}
        for t, (state, _) in enumerate(episode):
            if state not in first_visit:
                first_visit[state] = t

        # Compute discounted returns backward
        G = 0.0
        for t in range(len(episode) - 1, -1, -1):
            state, reward = episode[t]
            G = reward + gamma * G
            if first_visit[state] == t:
                returns_sum[state] += G
                returns_count[state] += 1

    # Average returns for visited states; unvisited states remain 0.0
    values = np.zeros(n_states, dtype=np.float64)
    visited = returns_count > 0
    values[visited] = returns_sum[visited] / returns_count[visited]

    return values