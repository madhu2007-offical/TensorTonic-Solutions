import torch

def kv_cache_decode_step(
    query: torch.Tensor, new_key: torch.Tensor, new_value: torch.Tensor,
    key_cache: torch.Tensor, value_cache: torch.Tensor,
    num_query_heads: int, num_kv_heads: int,
) -> dict:

    B, Hq, D = query.shape
    S = key_cache.shape[2]

    G = num_query_heads // num_kv_heads

    # Append new key and value to existing caches
    new_key_cache = torch.cat(
        [key_cache, new_key.unsqueeze(2)], dim=2
    )

    new_value_cache = torch.cat(
        [value_cache, new_value.unsqueeze(2)], dim=2
    )

    # Convert to float32 for attention calculations
    q = query.float()
    k = new_key_cache.float()
    v = new_value_cache.float()

    # Map each query head to its corresponding KV head
    head_indices = torch.arange(Hq, device=query.device) // G

    k = k[:, head_indices, :, :]
    v = v[:, head_indices, :, :]

    # Compute scaled attention scores
    scores = torch.matmul(
        q.unsqueeze(2),
        k.transpose(-2, -1)
    ).squeeze(2) / (D ** 0.5)

    # Softmax across sequence positions
    attention = torch.softmax(scores, dim=-1)

    # Weighted sum of values
    output = torch.matmul(
        attention.unsqueeze(2),
        v
    ).squeeze(2)

    return {
        "output": output.to(query.dtype),
        "new_key_cache": new_key_cache,
        "new_value_cache": new_value_cache
    }