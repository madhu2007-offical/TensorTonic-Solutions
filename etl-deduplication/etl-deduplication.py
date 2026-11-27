def deduplicate(records: list, key_columns: list, strategy: str) -> list:
    """
    Returns a list of selected records.
    """
    groups = {}
    key_order = []

    for record in records:
        key = tuple(record[col] for col in key_columns)
        if key not in groups:
            groups[key] = []
            key_order.append(key)
        groups[key].append(record)

    result = []
    for key in key_order:
        candidates = groups[key]
        if strategy == "first":
            chosen = candidates[0]
        elif strategy == "last":
            chosen = candidates[-1]
        elif strategy == "most_complete":
            chosen = min(
                candidates,
                key=lambda rec: sum(1 for v in rec.values() if v is None),
            )
        else:
            raise ValueError(f"Unsupported strategy: {strategy}")

        result.append(dict(chosen))

    return result