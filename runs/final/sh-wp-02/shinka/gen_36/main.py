# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
W = 3  # grams per window -> covers 6 bytes
THRESHOLD = 0.97
MID = 0.45
HC = 0x9E3779B97F4A7C15
PC = 0xC2B2AE3D27D4EB4F
M64 = (1 << 64) - 1


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = math.ceil(THRESHOLD * len(sampled))
    lo = math.ceil(MID * len(sampled))
    stop = grams[counts >= hi]
    mid = grams[(counts < hi) & (counts >= lo)]
    return (np.array([len(stop)], dtype="<u4").tobytes() + stop.astype("<u4").tobytes()
            + mid.astype("<u4").tobytes())


def split_shared(shared):
    if not shared:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint64)
    arr = np.frombuffer(shared, dtype="<u4").astype(np.uint64)
    ns = int(arr[0])
    return arr[1:1 + ns], arr[1 + ns:]


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0 or len(codes) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    stop, mid = split_shared(shared)
    mbytes = (len(mid) + 7) // 8
    size = (total - mbytes) * 8
    codes = codes_of(text)
    mbits = np.zeros(mbytes * 8, dtype=bool)
    bits = np.zeros(size, dtype=bool)
    if len(codes) >= W:
        ranks = (codes * np.uint64(HC)) >> np.uint64(2)
        isstop, _ = _member(stop, codes)
        ismid, _ = _member(mid, codes)
        ranks = np.where(isstop, ranks | np.uint64(3 << 62), ranks)
        ranks = np.where(ismid & ~isstop, ranks | np.uint64(2 << 62), ranks)
        nw = len(codes) - W + 1
        stack = np.stack([ranks[j:j + nw] for j in range(W)])
        arg = np.argmin(stack, axis=0)  # first minimum -> leftmost tie-break
        sel = np.unique(codes[np.arange(nw) + arg])
        s_stop, _ = _member(stop, sel)
        sel = sel[~s_stop]
        s_mid, at = _member(mid, sel)
        mbits[at[s_mid]] = True
        sel = sel[~s_mid]
        if len(sel):
            pos = ((sel * np.uint64(PC)) >> np.uint64(32)) % np.uint64(size)
            bits[pos.astype(np.int64)] = True
    return (np.packbits(mbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if len(query) < N + W - 1:
        return True
    c = _CACHE.get(shared)
    if c is None:
        s, m = split_shared(shared)
        c = (frozenset(s.tolist()), {v: i for i, v in enumerate(m.tolist())}, (len(m) + 7) // 8)
        _CACHE[shared] = c
    stop, midmap, mbytes = c
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    size = (total - mbytes) * 8
    codes = [int.from_bytes(query[i:i + N], "little") for i in range(len(query) - N + 1)]
    ranks = []
    for code in codes:
        r = ((code * HC) & M64) >> 2
        if code in stop:
            r |= 3 << 62
        elif code in midmap:
            r |= 2 << 62
        ranks.append(r)
    checked = set()
    for i in range(len(codes) - W + 1):
        best = i
        for j in range(i + 1, i + W):
            if ranks[j] < ranks[best]:
                best = j
        code = codes[best]
        if code in checked:
            continue
        checked.add(code)
        if code in stop:
            continue
        idx = midmap.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        p = (((code * PC) & M64) >> 32) % size
        if not (summary[mbytes + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END