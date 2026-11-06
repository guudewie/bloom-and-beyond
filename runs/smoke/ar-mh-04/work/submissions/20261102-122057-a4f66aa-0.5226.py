import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 6926
STEP = 3
N = 4
K = 1
THRESHOLD = 0.95
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


V = 24000
VB = V // 8


V3 = 4000
VB3 = V3 // 8


def codes3(data):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - 2, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(3):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return c


def split(shared):
    k = int.from_bytes(shared[:4], "little")
    m = int.from_bytes(shared[4 + k:8 + k], "little")
    return (np.frombuffer(shared[4:4 + k], dtype="<u8"), np.frombuffer(shared[8 + k:8 + k + m], dtype="<u8"),
            np.frombuffer(shared[8 + k + m:], dtype="<u8"))


def train(partitions) -> bytes:
    sampled, s3 = [], []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)))
            s3.append(np.unique(codes3(text)))
    g3, c3 = np.unique(np.concatenate(s3), return_counts=True)
    f3 = c3 / len(s3)
    mid3 = np.flatnonzero(f3 < 0.99)
    vocab3 = np.sort(g3[mid3[np.argsort(-f3[mid3], kind="stable")[:V3]]]).astype("<u8").tobytes()
    g, c = np.unique(np.concatenate(sampled), return_counts=True)
    f = c / len(sampled)
    stop = g[f >= THRESHOLD].astype("<u8").tobytes()
    mid = np.flatnonzero(f < THRESHOLD)
    order = mid[np.argsort(-f[mid], kind="stable")[:V]]
    vocab = np.sort(g[order]).astype("<u8").tobytes()
    return len(stop).to_bytes(4, "little") + stop + len(vocab).to_bytes(4, "little") + vocab + vocab3


def lookup(table, codes):
    if len(table) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(table, codes), len(table) - 1)
    return table[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, vocab, vocab3 = split(shared)
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - VB - VB3) * 8
    in3, at3 = lookup(vocab3, np.unique(codes3(text)))
    b3 = np.zeros(VB3 * 8, dtype=bool)
    b3[at3[in3]] = True
    codes = np.unique(codes_of(text))
    in_stop, _ = lookup(stop, codes)
    in_voc, at = lookup(vocab, codes)
    vb = np.zeros(VB * 8, dtype=bool)
    vb[at[in_voc]] = True
    rest = codes[~in_stop & ~in_voc]
    bits = np.zeros(size, dtype=bool)
    positions = ((rest * np.uint64(CONSTANTS[0])) >> np.uint64(32)) % np.uint64(size)
    bits[positions.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes() + np.packbits(vb, bitorder="little").tobytes() + np.packbits(b3, bitorder="little").tobytes()


_C = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _C:
        stop, vocab, vocab3 = split(shared)
        _C[shared] = (frozenset(stop.tolist()), {g: i for i, g in enumerate(vocab.tolist())},
                      {g: i for i, g in enumerate(vocab3.tolist())})
    stop, idx, idx3 = _C[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - VB - VB3) * 8
    base = size >> 3
    base3 = base + VB
    for i in range(len(query) - 2):
        p = idx3.get(int.from_bytes(query[i:i + 3], "little"))
        if p is not None and not (summary[base3 + (p >> 3)] >> (p & 7)) & 1:
            return False
    for i in range(len(query) - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        p = idx.get(code)
        if p is not None:
            if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
                return False
            continue
        position = (((code * CONSTANTS[0]) % (1 << 64)) >> 32) % size
        if not (summary[position >> 3] >> (position & 7)) & 1:
            return False
    return True
