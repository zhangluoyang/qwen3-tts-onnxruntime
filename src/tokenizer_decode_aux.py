from __future__ import annotations

import numpy as np


TOKENIZER_DECODE_AUX_INPUT_NAMES = frozenset(
    {"attention_mask", "rope_cos", "rope_sin"}
)


def build_tokenizer_decode_aux_inputs(
    codes_length: int,
    dtype: np.dtype = np.float16,
    *,
    sliding_window: int = 72,
    head_dim: int = 64,
    rope_theta: float = 10000.0,
) -> dict[str, np.ndarray]:
    """Build the exact sliding mask and RoPE tensors consumed by tokenizer decode.

    The arithmetic mirrors the exported FP16 decoder: the RoPE inverse
    frequencies and the position products are rounded to the ONNX input dtype
    before cos/sin are evaluated.
    """
    codes_length = int(codes_length)
    sliding_window = int(sliding_window)
    head_dim = int(head_dim)
    dtype = np.dtype(dtype)
    if codes_length <= 0:
        raise ValueError(f"codes_length must be positive, got {codes_length}")
    if sliding_window <= 0:
        raise ValueError(f"sliding_window must be positive, got {sliding_window}")
    if head_dim <= 0 or head_dim % 2:
        raise ValueError(f"head_dim must be a positive even number, got {head_dim}")
    if dtype not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise TypeError(f"tokenizer decode aux inputs require float16/float32, got {dtype}")

    positions = np.arange(codes_length, dtype=np.int64)
    query_positions = positions[:, None]
    key_positions = positions[None, :]
    allowed = (
        (key_positions > query_positions - sliding_window)
        & (key_positions <= query_positions)
    )
    attention_mask = np.full(
        (1, 1, codes_length, codes_length),
        np.finfo(dtype).min,
        dtype=dtype,
    )
    attention_mask[0, 0, allowed] = 0

    frequency_indices = np.arange(0, head_dim, 2, dtype=np.float32)
    inv_freq = np.float32(1.0) / np.power(
        np.float32(rope_theta),
        frequency_indices / np.float32(head_dim),
    )
    inv_freq = inv_freq.astype(dtype)
    position_values = positions.astype(dtype)
    freqs = (position_values[:, None] * inv_freq[None, :]).astype(dtype)
    embedding = np.concatenate((freqs, freqs), axis=-1)
    rope_cos = np.cos(embedding).astype(dtype, copy=False)[None, :, :]
    rope_sin = np.sin(embedding).astype(dtype, copy=False)[None, :, :]

    return {
        "attention_mask": np.ascontiguousarray(attention_mask),
        "rope_cos": np.ascontiguousarray(rope_cos),
        "rope_sin": np.ascontiguousarray(rope_sin),
    }
