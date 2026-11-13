# EVOLVE-BLOCK-START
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


W = 3
MIX = 0x9E3779B1
HC = 0x9E3779B97F4A7C15


def mixed(codes):
    return (codes * np.uint64(MIX)) & np.uint64(0xFFFFFFFF)


def train(partitions) -> bytes:
    counts = np.zeros(65536, dtype=np.int64)
    n = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        n += 1
        m = mixed(np.unique(codes_of(text)))
        counts += np.bincount((m >> np.uint64(16)).astype(np.int64), minlength=65536)
    q = np.minimum(255, counts * 255 // max(n, 1))
    return q.astype(np.uint8).tobytes()


def keys_of(codes, table):
    m = mixed(codes)
    df = table[(m >> np.uint64(16)).astype(np.int64)].astype(np.uint64)
    return (df << np.uint64(32)) | m


def build(text: bytes, shared: bytes) -> bytes:
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    table = np.frombuffer(shared, dtype=np.uint8)
    keys = keys_of(codes_of(text), table)
    bits = np.zeros(size, dtype=bool)
    if len(keys) >= W:
        nw = len(keys) - W + 1
        mn = keys[:nw].copy()
        for j in range(1, W):
            mn = np.minimum(mn, keys[j:j + nw])
        mn = np.unique(mn)
        positions = ((mn * np.uint64(HC)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if len(query) < N + W - 1:
        return True
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    keys = []
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        m = (code * MIX) & 0xFFFFFFFF
        keys.append((shared[m >> 16] << 32) | m)
    seen = set()
    for i in range(len(keys) - W + 1):
        k = min(keys[i:i + W])
        if k in seen:
            continue
        seen.add(k)
        position = (((k * HC) % (1 << 64)) >> 32) % size
        if not (summary[position >> 3] >> (position & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END