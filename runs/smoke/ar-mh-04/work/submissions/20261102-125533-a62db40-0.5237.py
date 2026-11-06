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


V = 30000
VB = V // 8


def encode(arr):
    out = bytearray()
    prev = 0
    for v in arr.tolist():
        d = v - prev
        prev = v
        while d >= 128:
            out.append((d & 127) | 128)
            d >>= 7
        out.append(d)
    return bytes(out)


def decode(data):
    vals, cur, shift = [], 0, 0
    for b in data:
        cur |= (b & 127) << shift
        if b & 128:
            shift += 7
        else:
            vals.append(cur)
            cur, shift = 0, 0
    return np.cumsum(np.array(vals, dtype=np.uint64)).astype(np.uint32)


_SPLIT = {}


def split(shared):
    if shared not in _SPLIT:
        k = int.from_bytes(shared[:4], "little")
        _SPLIT[shared] = (decode(shared[4:4 + k]), decode(shared[4 + k:]))
    return _SPLIT[shared]


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    g, c = np.unique(np.concatenate(sampled), return_counts=True)
    f = c / len(sampled)
    stop = encode(g[f >= THRESHOLD])
    mid = np.flatnonzero(f < THRESHOLD)
    order = mid[np.argsort(-f[mid], kind="stable")[:V]]
    vocab = encode(np.sort(g[order]))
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
    return True
