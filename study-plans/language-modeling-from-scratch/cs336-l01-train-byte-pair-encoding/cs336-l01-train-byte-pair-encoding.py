from collections import Counter


def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    """
    Returns a dictionary of learned vocab entries and ordered merges.
    """
    if vocab_size <= 256 or not corpus:
        return {"vocab": [], "merges": []}

    # Map token_id -> bytes object for lexicographical tie-breaking and output
    id_to_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    # Encode each string independently into a list of integer byte IDs
    sequences: list[list[int]] = [list(s.encode("utf-8")) for s in corpus]

    vocab: list[list] = []
    merges: list[list[int]] = []
    next_id = 256

    while next_id < vocab_size:
        pair_counts: Counter[tuple[int, int]] = Counter()
        for seq in sequences:
            for i in range(len(seq) - 1):
                pair_counts[(seq[i], seq[i + 1])] += 1

        if not pair_counts:
            break

        # Break ties by lexicographically greater left byte string, then right byte string
        best_pair = max(
            pair_counts.keys(),
            key=lambda p: (pair_counts[p], id_to_bytes[p[0]], id_to_bytes[p[1]]),
        )

        left_id, right_id = best_pair
        new_bytes = id_to_bytes[left_id] + id_to_bytes[right_id]
        id_to_bytes[next_id] = new_bytes

        vocab.append([next_id, list(new_bytes)])
        merges.append([left_id, right_id, next_id])

        # Non-overlapping left-to-right replacement within each sequence
        new_sequences: list[list[int]] = []
        for seq in sequences:
            merged_seq: list[int] = []
            i = 0
            n = len(seq)
            while i < n:
                if i < n - 1 and seq[i] == left_id and seq[i + 1] == right_id:
                    merged_seq.append(next_id)
                    i += 2
                else:
                    merged_seq.append(seq[i])
                    i += 1
            new_sequences.append(merged_seq)

        sequences = new_sequences
        next_id += 1

    return {"vocab": vocab, "merges": merges}