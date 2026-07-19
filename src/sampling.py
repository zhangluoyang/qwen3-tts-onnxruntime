from __future__ import annotations

import numpy as np


def softmax(x):
    x = np.asarray(x)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def _softmax_1d(scores):
    scores = np.asarray(scores, dtype=np.float32)
    scores = scores - np.max(scores)
    exp_scores = np.exp(scores)
    total = np.sum(exp_scores)
    if not np.isfinite(total) or total <= 0.0:
        return np.full(scores.shape, 1.0 / scores.size, dtype=np.float32)
    return exp_scores / total


def _sample_from_probs(indices, probs, rng):
    cdf = np.cumsum(probs)
    sample = float(rng.random()) * float(cdf[-1])
    pos = int(np.searchsorted(cdf, sample, side="right"))
    if pos >= indices.shape[0]:
        pos = indices.shape[0] - 1
    return int(indices[pos])


def _top_k_indices(scores, top_k):
    vocab_size = scores.shape[0]
    if top_k is None or top_k <= 0 or top_k >= vocab_size:
        indices = np.arange(vocab_size, dtype=np.int64)
        return indices[np.lexsort((indices, scores[indices]))]
    k = int(top_k)
    if k == 1:
        return np.array([int(np.argmax(scores))], dtype=np.int64)
    indices = np.arange(vocab_size, dtype=np.int64)
    # 按 (logit, token_id) 升序确定 top-k 的成员和内部顺序，连 kth 边界
    # 出现相同 logit 时也能在 Python/C++ 选择相同 token。
    ordered = indices[np.lexsort((indices, scores))]
    return ordered[-k:]


def _apply_top_p_to_indices(scores, indices, top_p):
    if top_p is None or top_p >= 1.0 or indices.shape[0] <= 1:
        return indices, None

    ordered = indices[np.lexsort((indices, -scores[indices]))]
    probs = _softmax_1d(scores[ordered])
    cum = np.cumsum(probs)
    remove = cum > float(top_p)
    if remove.size:
        remove[1:] = remove[:-1]
        remove[0] = False
    keep = ~remove
    kept = ordered[keep]
    if kept.shape[0] == 0:
        return ordered[:1], None
    # 过滤后由 sample_token 对保留集合重新 softmax；与 C++ 共用同一
    # 浮点运算顺序，避免一次归一化结果再次归一化造成边界差异。
    return kept, None


def top_k_top_p_filter(logits, top_k=50, top_p=1.0):
    logits = logits.copy()
    if top_k is not None and top_k > 0 and top_k < logits.shape[-1]:
        kth = np.partition(logits, -top_k)[-top_k]
        logits[logits < kth] = -np.inf
    if top_p is not None and top_p < 1.0:
        order = np.argsort(-logits)
        sorted_logits = logits[order]
        probs = softmax(sorted_logits)
        cum = np.cumsum(probs)
        remove = cum > top_p
        if remove.size:
            remove[1:] = remove[:-1]
            remove[0] = False
            logits[order[remove]] = -np.inf
    return logits


def sample_token(logits, rng, do_sample=True, top_k=50, top_p=1.0, temperature=0.9):
    logits = np.asarray(logits, dtype=np.float32).reshape(-1)
    if not do_sample:
        return int(np.argmax(logits))

    if temperature is not None and temperature > 0.0 and temperature != 1.0:
        scores = logits / float(temperature)
    else:
        scores = logits

    indices = _top_k_indices(scores, top_k)
    indices, probs = _apply_top_p_to_indices(scores, indices, top_p)
    if indices.shape[0] == 1:
        return int(indices[0])
    if probs is None:
        probs = _softmax_1d(scores[indices])
    return _sample_from_probs(indices, probs, rng)


def apply_repetition_penalty(logits, generated, penalty):
    if not generated or penalty is None or penalty == 1.0:
        return logits
    logits = logits.copy()
    tokens = np.unique(np.asarray(generated, dtype=np.int64))
    tokens = tokens[(tokens >= 0) & (tokens < logits.shape[-1])]
    if tokens.size == 0:
        return logits
    selected = logits[tokens]
    logits[tokens] = np.where(selected < 0, selected * penalty, selected / penalty)
    return logits
