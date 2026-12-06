def canonical_preference_pairs(records: list) -> dict:
    """
    Returns a dict with pairs: a list of prompt_id, winner_id, loser_id dictionaries.
    """
    pairs = []

    for record in records:
        prompt_id = record["prompt_id"]
        # Sort a shallow copy by ascending rank (1 is best) without mutating input
        ranked = sorted(record["candidates"], key=lambda c: c["rank"])
        k = len(ranked)

        for i in range(k):
            winner_id = ranked[i]["id"]
            for j in range(i + 1, k):
                pairs.append(
                    {
                        "prompt_id": prompt_id,
                        "winner_id": winner_id,
                        "loser_id": ranked[j]["id"],
                    }
                )

    return {"pairs": pairs}