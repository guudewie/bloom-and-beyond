import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 6926
STEP = 1
N = 4
K = 1
THRESHOLD = 0.987
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


SAMP = 16
V = 27000
VB = V // 8


def split(shared):
    k = int.from_bytes(shared[:4], "little")
    return np.frombuffer(shared[4:4 + k], dtype="<u4"), np.frombuffer(shared[4 + k:], dtype="<u4")


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    g, c = np.unique(np.concatenate(sampled), return_counts=True)
    f = c / len(sampled)
    stop = g[f >= THRESHOLD].astype("<u4").tobytes()
    mid = np.flatnonzero(f < THRESHOLD)
    order = mid[np.argsort(-f[mid], kind="stable")[:V]]
    vocab = np.sort(g[order]).astype("<u4").tobytes()
    return len(stop).to_bytes(4, "little") + stop + vocab


def lookup(table, codes):
    if len(table) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(table, codes), len(table) - 1)
    return table[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, vocab = split(shared)
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - VB) * 8
    codes = np.unique(codes_of(text))
    in_stop, _ = lookup(stop, codes)
    in_voc, at = lookup(vocab, codes)
    vb = np.zeros(VB * 8, dtype=bool)
    vb[at[in_voc]] = True
    rest = codes[~in_stop & ~in_voc]
    bits = np.zeros(size, dtype=bool)
    positions = ((rest * np.uint64(CONSTANTS[0])) >> np.uint64(32)) % np.uint64(size)
    bits[positions.astype(np.int64)] = True
    a = codes_of(text)
    if len(a) > 1:
        known = lookup(stop, a)[0] | lookup(vocab, a)[0]
        both = known[:-1] & known[1:]
        c5 = (a[:-1][both]) | (a[1:][both] >> np.uint64(24)) << np.uint64(32)
        c5 = c5[((c5 * np.uint64(0xD6E8FEB86659FD93)) >> np.uint64(40)) % np.uint64(SAMP) == 0]
        c5 = np.unique(c5)
        positions = ((c5 * np.uint64(CONSTANTS[0])) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes() + np.packbits(vb, bitorder="little").tobytes()


_C = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _C:
        stop, vocab = split(shared)
        _C[shared] = (frozenset(stop.tolist()), {g: i for i, g in enumerate(vocab.tolist())})
    stop, idx = _C[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - VB) * 8
    base = size >> 3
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
    if len(query) >= 5:
        known = []
        for i in range(len(query) - 3):
            code = int.from_bytes(query[i:i + 4], "little")
            known.append(code in stop or code in idx)
        for i in range(len(query) - 4):
            if known[i] and known[i + 1]:
                code = int.from_bytes(query[i:i + 4], "little") | (query[i + 4] << 32)
                if (((code * 0xD6E8FEB86659FD93) % (1 << 64)) >> 40) % SAMP != 0:
                    continue
                position = (((code * CONSTANTS[0]) % (1 << 64)) >> 32) % size
                if not (summary[position >> 3] >> (position & 7)) & 1:
                    return False
    return True
