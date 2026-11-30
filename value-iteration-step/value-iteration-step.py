def value_iteration_step(values: list, transitions: list, rewards: list, gamma: float) -> list[float]:
    """
    Returns one updated floating-point value for every state.
    """
    new_values = []
    for state_transitions, state_rewards in zip(transitions, rewards):
        best_action_value = max(
            r + gamma * sum(p * v for p, v in zip(probs, values))
            for probs, r in zip(state_transitions, state_rewards)
        )
        new_values.append(float(best_action_value))
    return new_values