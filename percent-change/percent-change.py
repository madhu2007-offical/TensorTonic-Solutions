def percent_change(series: list) -> list:
    """
    Returns the fractional change between consecutive values.
    """
    changes = []
    for i in range(1, len(series)):
        prev = series[i - 1]
        curr = series[i]
        if prev == 0:
            changes.append(0.0)
        else:
            changes.append((curr - prev) / prev)
    return changes