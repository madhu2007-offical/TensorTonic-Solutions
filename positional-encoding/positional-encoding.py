import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    pe = np.zeros((seq_len, d_model), dtype=float)
    
    # Column vector of positions: shape (seq_len, 1)
    positions = np.arange(seq_len, dtype=float)[:, np.newaxis]
    
    # Even dimension indices: [0, 2, 4, ...], shape (ceil(d_model / 2),)
    even_indices = np.arange(0, d_model, 2, dtype=float)
    div_term = np.exp(even_indices * (-np.log(base) / d_model))
    
    # Broadcast (seq_len, 1) * (ceil(d_model / 2),) -> (seq_len, ceil(d_model / 2))
    pe[:, 0::2] = np.sin(positions * div_term)
    
    # Odd columns take the first floor(d_model / 2) frequencies
    if d_model > 1:
        pe[:, 1::2] = np.cos(positions * div_term[: d_model // 2])
        
    return pe