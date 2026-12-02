import numpy as np


def initialize_mcts_edges(
    policy_logits: np.ndarray, legal_mask: np.ndarray
) -> dict:
  """
    Returns: N as an int64 array; W, Q, and P as float64 arrays in a dictionary.
    """
  logits = np.asarray(policy_logits, dtype=np.float64)
  mask = np.asarray(legal_mask, dtype=bool)
  n_actions = logits.shape[0]

  N = np.zeros(n_actions, dtype=np.int64)
  W = np.zeros(n_actions, dtype=np.float64)
  Q = np.zeros(n_actions, dtype=np.float64)
  P = np.zeros(n_actions, dtype=np.float64)

  legal_logits = logits[mask]
  shifted = legal_logits - np.max(legal_logits)
  exp_logits = np.exp(shifted)
  P[mask] = exp_logits / np.sum(exp_logits)

  return {
      "N": N,
      "W": W,
      "Q": Q,
      "P": P,
  }