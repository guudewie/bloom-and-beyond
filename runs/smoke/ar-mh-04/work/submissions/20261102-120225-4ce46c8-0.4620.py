import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 6926
STEP = 10
N = 4
K = 1
THRESHOLD = 0.9
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


V = 12000
TARGET = 0.3
VB = V // 8


def gram_codes(data, n):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return c


def split(shared):
    k = int.from_bytes(shared[:4], "little")
    return np.frombuffer(shared[4:4 + k], dtype="<u8"), np.frombuffer(shared[4 + k:], dtype="<u8")


def train(partitions) -> bytes:
    s4, s5 = [], []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            s4.append(np.unique(gram_codes(text, 4)))
            s5.append(np.unique(gram_codes(text, 5)))
    g, c = np.unique(np.concatenate(s4), return_counts=True)
    stop = g[c >= math.ceil(THRESHOLD * len(s4))]
    g, c = np.unique(np.concatenate(s5), return_counts=True)
    order = np.argsort(np.abs(c / len(s5) - TARGET), kind="stable")[:V]
    vocab = np.sort(g[order])
    stop = stop.astype("<u8").tobytes()
    return len(stop).to_bytes(4, "little") + stop + vocab.astype("<u8").tobytes()


def build(text: bytes, shared: bytes) -> bytes:
    stop, vocab = split(shared)
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - VB) * 8
    codes = codes_of(text)
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    bits = np.zeros(size, dtype=bool)
    positions = ((codes * np.uint64(CONSTANTS[0])) >> np.uint64(32)) % np.uint64(size)
    bits[positions.astype(np.int64)] = True
    c5 = np.unique(gram_codes(text, 5))
    at = np.minimum(np.searchsorted(vocab, c5), len(vocab) - 1)
    at = at[vocab[at] == c5]
    vb = np.zeros(VB * 8, dtype=bool)
    vb[at] = True
    return np.packbits(bits, bitorder="little").tobytes() + np.packbits(vb, bitorder="little").tobytes()


_C = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _C:
        stop, vocab = split(shared)
        _C[shared] = (frozenset(stop.tolist()), {g: i for i, g in enumerate(vocab.tolist())})
    stop, idx = _C[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - VB) * 8
    base = size >> 3
    for i in range(len(query) - 4 + 1):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        position = (((code * CONSTANTS[0]) % (1 << 64)) >> 32) % size
        if not (summary[position >> 3] >> (position & 7)) & 1:
            return False
    for i in range(len(query) - 5 + 1):
        p = idx.get(int.from_bytes(query[i:i + 5], "little"))
        if p is not None and not (summary[base + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
