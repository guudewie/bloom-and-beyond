# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 9423
STEP = 10
N = 4
K = 1
THRESHOLD = 0.35
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


H6 = 0x9E3779B97F4A7C15
M4 = 20000
M6 = 10000


def h6_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - 5, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(6):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return ((c * np.uint64(H6)) >> np.uint64(32)).astype(np.uint32)


def train(partitions) -> bytes:
    sampled = []
    s6 = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)).astype(np.uint32))
        if i % 30 == 0:
            s6.append(np.unique(h6_of(text)))
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    order = np.argsort(-counts, kind="stable")[:M4]
    g4 = np.sort(grams[order]).astype("<u4")
    g, c = np.unique(np.concatenate(s6), return_counts=True)
    del s6
    n6 = len(s6) if False else None
    tot = max(1, (PARTITIONS + 29) // 30)
    ok = c <= 0.9 * tot
    g, c = g[ok], c[ok]
    order = np.argsort(-c, kind="stable")[:M6]
    g6 = np.sort(g[order]).astype("<u4")
    head = np.array([len(g4), len(g6)], dtype="<u4")
    return head.tobytes() + g4.tobytes() + g6.tobytes()


def _parse(shared):
    a, b = np.frombuffer(shared[:8], dtype="<u4").tolist()
    g4 = np.frombuffer(shared[8:8 + 4 * a], dtype="<u4").astype(np.uint64)
    g6 = np.frombuffer(shared[8 + 4 * a:8 + 4 * a + 4 * b], dtype="<u4")
    return g4, g6


def _sizes(shared):
    a, b = np.frombuffer(shared[:8], dtype="<u4").tolist()
    d = a + b
    dbytes = (d + 7) // 8
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    return d, dbytes, (total - dbytes - 1) * 8


def build(text: bytes, shared: bytes) -> bytes:
    d, dbytes, size = _sizes(shared)
    codes = np.unique(codes_of(text))
    stop, g6 = _parse(shared)
    dbits = np.zeros(dbytes * 8, dtype=bool)
    if len(g6):
        h = np.unique(h6_of(text))
        if len(h):
            at = np.minimum(np.searchsorted(g6, h), len(g6) - 1)
            hit = g6[at] == h
            dbits[len(stop) + at[hit]] = True
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        hit = stop[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    n = max(len(codes), 1)
    k = int(min(3, max(1, round(0.693 * size / n))))
    for constant in ALLC[:k]:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


ALLC = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        g4, g6 = _parse(shared)
        a = len(g4)
        _STOP_SETS[shared] = ({c: i for i, c in enumerate(g4.tolist())},
                              {c: a + i for i, c in enumerate(g6.tolist())},
                              _sizes(shared))
    stop, d6, (d, dbytes, size) = _STOP_SETS[shared]
    consts = ALLC[:summary[0]]
    summary = summary[1:]
    if d6:
        for i in range(len(query) - 5):
            c = int.from_bytes(query[i:i + 6], "little")
            hv = ((c * H6) % (1 << 64)) >> 32
            idx = d6.get(hv)
            if idx is not None and not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        idx = stop.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        for constant in consts:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[dbytes + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END