def retraining_policy(daily_stats: list, config: dict) -> list:
    """
    Returns a list of retraining day numbers.
    """
    drift_threshold = config["drift_threshold"]
    performance_threshold = config["performance_threshold"]
    max_staleness = config["max_staleness"]
    cooldown = config["cooldown"]
    retrain_cost = config["retrain_cost"]
    remaining_budget = config["budget"]

    days_since_retrain = 0
    last_retrain_day = None
    retrain_days = []

    for stat in daily_stats:
        day = stat["day"]
        drift_score = stat["drift_score"]
        performance = stat["performance"]

        days_since_retrain += 1

        needs_retrain = (
            drift_score > drift_threshold
            or performance < performance_threshold
            or days_since_retrain >= max_staleness
        )

        if needs_retrain:
            cooldown_ok = (
                True
                if last_retrain_day is None
                else (day - last_retrain_day) >= cooldown
            )
            budget_ok = remaining_budget >= retrain_cost

            if cooldown_ok and budget_ok:
                retrain_days.append(day)
                remaining_budget -= retrain_cost
                last_retrain_day = day
                days_since_retrain = 0

    return retrain_days