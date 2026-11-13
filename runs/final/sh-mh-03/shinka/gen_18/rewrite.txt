# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
W = 3
THRESHOLD = 0.9
KNOWN = 30000
HC = 0x9E3779B97F4A7C15
BC = 0xC2B2AE3D27D4EB4F
STOPCNT = 1 << 20


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)).astype(np.uint32) for i, t in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    thr = math.ceil(THRESHOLD * len(sampled))
    stop = np.sort(grams[counts >= thr])
    rest = counts < thr
    g2, c2 = grams[rest], counts[rest]
    order = np.argsort(-c2, kind="stable")[:KNOWN]
    kg = g2[order]
    kc = c2[order]
    o = np.argsort(kg)
    kg, kc = kg[o], kc[o]
    head = np.array([len(stop), len(kg)], dtype="<u4")
    return (head.tobytes() + stop.astype("<u4").tobytes() + kg.astype("<u4").tobytes()
            + kc.astype("<u2").tobytes())


def _parse(shared):
    head = np.frombuffer(shared[:8], dtype="<u4")
    ns, nk = int(head[0]), int(head[1])
    p = 8
    stop = np.frombuffer(shared[p:p + 4 * ns], dtype="<u4").astype(np.uint64); p += 4 * ns
    kg = np.frombuffer(shared[p:p + 4 * nk], dtype="<u4").astype(np.uint64); p += 4 * nk
    kc = np.frombuffer(shared[p:p + 2 * nk], dtype="<u2").astype(np.uint64)
    return stop, kg, kc


def _size(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8


def build(text: bytes, shared: bytes) -> bytes:
    stop, kg, kc = _parse(shared)
    size = _size(shared)
    codes = codes_of(text)
    bits = np.zeros(size, dtype=bool)
    n = len(codes)
    if n >= W:
        cnt = np.zeros(n, dtype=np.uint64)
        if len(kg):
            at = np.minimum(np.searchsorted(kg, codes), len(kg) - 1)
            hit = kg[at] == codes
            cnt[hit] = kc[at[hit]]
        isstop = np.zeros(n, dtype=bool)
        if len(stop):
            at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
            isstop = stop[at] == codes
            cnt[isstop] = STOPCNT
        h = (codes * np.uint64(HC)) >> np.uint64(32)
        keys = (cnt << np.uint64(32)) | h
        nw = n - W + 1
        mk = keys[:nw].copy()
        for j in range(1, W):
            mk = np.minimum(mk, keys[j:j + nw])
        sel = np.zeros(n, dtype=bool)
        for j in range(W):
            sel[j:j + nw] |= keys[j:j + nw] == mk
        sel &= ~isstop
        s = np.unique(codes[sel])
        pos = ((s * np.uint64(BC)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if len(query) < N + W - 1:
        return True
    if shared not in _CACHE:
        s, kg, kc = _parse(shared)
        _CACHE[shared] = (frozenset(s.tolist()), dict(zip(kg.tolist(), kc.tolist())), _size(shared))
    stop, known, size = _CACHE[shared]
    M = (1 << 64) - 1
    codes = [int.from_bytes(query[i:i + N], "little") for i in range(len(query) - N + 1)]
    keys = []
    for c in codes:
        cnt = STOPCNT if c in stop else known.get(c, 0)
        keys.append((cnt << 32) | (((c * HC) & M) >> 32))
    checked = set()
    for i in range(len(codes) - W + 1):
        win = keys[i:i + W]
        m = min(win)
        j = i + win.index(m)
        c = codes[j]
        if c in stop or c in checked:
            continue
        checked.add(c)
        p = (((c * BC) & M) >> 32) % size
        if not (summary[p >> 3] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END