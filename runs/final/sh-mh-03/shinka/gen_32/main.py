# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.95
C1 = 0x9E3779B97F4A7C15
C2 = 0xC2B2AE3D27D4EB4F
M64 = (1 << 64) - 1


def codes_of(data: bytes, n=N) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


EXACT = 20000


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)).astype(np.uint32) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    thr = math.ceil(THRESHOLD * len(sampled))
    stop = np.sort(grams[counts >= thr])
    rest = counts < thr
    g2, c2 = grams[rest], counts[rest]
    order = np.argsort(-c2, kind="stable")[:EXACT]
    exact = np.sort(g2[order])
    head = np.array([len(stop), len(exact)], dtype="<u4")
    return head.tobytes() + stop.astype("<u4").tobytes() + exact.astype("<u4").tobytes()


def _parse(shared):
    head = np.frombuffer(shared[:8], dtype="<u4")
    ns, ne = int(head[0]), int(head[1])
    stop = np.frombuffer(shared[8:8 + 4 * ns], dtype="<u4").astype(np.uint64)
    exact = np.frombuffer(shared[8 + 4 * ns:8 + 4 * ns + 4 * ne], dtype="<u4").astype(np.uint64)
    return stop, exact


def _member(arr, codes):
    if len(arr) == 0 or len(codes) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
    return arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, exact = _parse(shared)
    ebytes = (len(exact) + 7) // 8
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - ebytes) * 8
    allc = codes_of(text)
    codes = np.unique(allc)
    sm, _ = _member(stop, codes)
    codes = codes[~sm]
    ebits = np.zeros(ebytes * 8, dtype=bool)
    hit, at = _member(exact, codes)
    ebits[at[hit]] = True
    codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    # 5-grams with stop prefix
    buf = np.frombuffer(text, dtype=np.uint8)
    if len(allc) >= 2:
        pre = allc[:-1]
        m, _ = _member(stop, pre)
        c5 = np.unique(pre[m] | (buf[4:4 + len(pre)][m].astype(np.uint64) << np.uint64(32)))
        if len(c5):
            pos = ((c5 * np.uint64(C2)) >> np.uint64(32)) % np.uint64(size)
            bits[pos.astype(np.int64)] = True
    return np.packbits(ebits, bitorder="little").tobytes() + np.packbits(bits, bitorder="little").tobytes()


_STOP_SETS = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        s, e = _parse(shared)
        _STOP_SETS[shared] = (frozenset(s.tolist()), {c: i for i, c in enumerate(e.tolist())}, (len(e) + 7) // 8)
    stop, emap, ebytes = _STOP_SETS[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - ebytes) * 8
    L = len(query)
    for i in range(L - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            if i + 4 < L:
                c5 = code | (query[i + 4] << 32)
                position = (((c5 * C2) & M64) >> 32) % size
                if not (summary[ebytes + (position >> 3)] >> (position & 7)) & 1:
                    return False
            continue
        j = emap.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        position = (((code * C1) & M64) >> 32) % size
        if not (summary[ebytes + (position >> 3)] >> (position & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END