# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.9
C1 = 0x9E3779B97F4A7C15
C2 = 0xC2B2AE3D27D4EB4F
EXACT = 12000


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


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
    smask, _ = _member(stop, allc)
    # 8-grams made of two stop 4-grams
    if len(allc) > 4:
        pm = smask[:-4] & smask[4:]
        c8 = allc[:-4][pm] | (allc[4:][pm] << np.uint64(32))
        c8 = np.unique(c8)
    else:
        c8 = np.zeros(0, dtype=np.uint64)
    codes = np.unique(allc[~smask])
    ebits = np.zeros(ebytes * 8, dtype=bool)
    hit, at = _member(exact, codes)
    ebits[at[hit]] = True
    codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    with np.errstate(over="ignore"):
        p1 = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
        bits[p1.astype(np.int64)] = True
        if len(c8):
            p2 = ((c8 * np.uint64(C2)) >> np.uint64(32)) % np.uint64(size)
            bits[p2.astype(np.int64)] = True
    return np.packbits(ebits, bitorder="little").tobytes() + np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}
M64 = (1 << 64) - 1


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        s, e = _parse(shared)
        _CACHE[shared] = (frozenset(s.tolist()), {c: i for i, c in enumerate(e.tolist())}, (len(e) + 7) // 8)
    stop, emap, ebytes = _CACHE[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - ebytes) * 8
    n = len(query) - N + 1
    if n <= 0:
        return True
    codes = [int.from_bytes(query[i:i + N], "little") for i in range(n)]
    isstop = [c in stop for c in codes]
    for i in range(n):
        code = codes[i]
        if isstop[i]:
            if i + 4 < n and isstop[i + 4]:
                c8 = code | (codes[i + 4] << 32)
                position = (((c8 * C2) & M64) >> 32) % size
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