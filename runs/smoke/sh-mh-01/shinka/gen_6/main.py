# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
VOCAB = 49000


def codes_of(data: bytes) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    n = len(sampled)
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    del sampled
    p = counts / float(n)
    score = p * (1.0 - p)
    if len(grams) > VOCAB:
        order = np.argsort(-score, kind="stable")[:VOCAB]
        grams = grams[order]
    grams = np.sort(grams)
    return grams.astype("<u4").tobytes()


def build(text: bytes, shared: bytes) -> bytes:
    vocab = np.frombuffer(shared, dtype="<u4").astype(np.uint64)
    bits = np.zeros(((len(vocab) + 7) // 8) * 8, dtype=bool)
    codes = np.unique(codes_of(text))
    if len(vocab) and len(codes):
        at = np.minimum(np.searchsorted(vocab, codes), len(vocab) - 1)
        hit = vocab[at] == codes
        bits[at[hit]] = True
    return np.packbits(bits, bitorder="little").tobytes()


_VOCABS = {}  # shared summary -> dict gram code -> index


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    d = _VOCABS.get(shared)
    if d is None:
        arr = np.frombuffer(shared, dtype="<u4").tolist()
        d = {c: i for i, c in enumerate(arr)}
        _VOCABS[shared] = d
    for i in range(len(query) - N + 1):
        idx = d.get(int.from_bytes(query[i:i + N], "little"))
        if idx is None:
            continue
        if not (summary[idx >> 3] >> (idx & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END
