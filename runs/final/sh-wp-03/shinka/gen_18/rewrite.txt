# EVOLVE-BLOCK-START
import math
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.9
C = 0x9E3779B97F4A7C15
C2 = 0xC2B2AE3D27D4EB4F
MID_CAP = 22000
MID_LOW = 0.25
FRAC5 = 0.3


def codes_of(data, n=N):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)) for i, t in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = math.ceil(THRESHOLD * len(sampled))
    stop = np.sort(grams[counts >= hi])
    sel = (counts < hi) & (counts >= MID_LOW * len(sampled))
    mg, mc = grams[sel], counts[sel]
    order = np.argsort(-mc, kind="stable")[:MID_CAP]
    mid = np.sort(mg[order])
    mid = mid[:(len(mid) // 8) * 8]
    head = np.array([len(stop), len(mid)], dtype="<u4").tobytes()
    return head + stop.astype("<u4").tobytes() + mid.astype("<u4").tobytes()


def _parse(shared):
    ns, nm = (int(x) for x in np.frombuffer(shared[:8], dtype="<u4"))
    stop = np.frombuffer(shared[8:8 + 4 * ns], dtype="<u4").astype(np.uint64)
    mid = np.frombuffer(shared[8 + 4 * ns:8 + 4 * ns + 4 * nm], dtype="<u4").astype(np.uint64)
    return stop, mid


def _sizes(shared, midbytes):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - midbytes
    b5 = int(total * FRAC5)
    return (total - b5) * 8, b5 * 8


def _isin(sorted_arr, x):
    if len(sorted_arr) == 0 or len(x) == 0:
        return np.zeros(len(x), dtype=bool)
    at = np.minimum(np.searchsorted(sorted_arr, x), len(sorted_arr) - 1)
    return sorted_arr[at] == x


def build(text: bytes, shared: bytes) -> bytes:
    stop, mid = _parse(shared)
    midbytes = len(mid) // 8
    s4, s5 = _sizes(shared, midbytes)
    allc = codes_of(text)
    codes = np.unique(allc)
    codes = codes[~_isin(stop, codes)]
    midbits = np.zeros(len(mid), dtype=bool)
    if len(mid) and len(codes):
        at = np.minimum(np.searchsorted(mid, codes), len(mid) - 1)
        hit = mid[at] == codes
        midbits[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(s4, dtype=bool)
    pos = ((codes * np.uint64(C)) >> np.uint64(32)) % np.uint64(s4)
    bits[pos.astype(np.int64)] = True
    bits5 = np.zeros(s5, dtype=bool)
    if len(allc) >= 2 and s5 > 0:
        rare = ~(_isin(stop, allc) | _isin(mid, allc))
        ok = rare[:-1] & rare[1:]
        c5 = np.unique(codes_of(text, 5)[ok])
        p5 = ((c5 * np.uint64(C2)) >> np.uint64(32)) % np.uint64(s5)
        bits5[p5.astype(np.int64)] = True
    return (np.packbits(midbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes()
            + np.packbits(bits5, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        stop, mid = _parse(shared)
        _CACHE[shared] = (frozenset(stop.tolist()),
                          {c: i for i, c in enumerate(mid.tolist())}, len(mid) // 8)
    stop, mid, midbytes = _CACHE[shared]
    s4, s5 = _sizes(shared, midbytes)
    off5 = midbytes + s4 // 8
    M = 1 << 64
    prev_rare = False
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            prev_rare = False
            continue
        j = mid.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            prev_rare = False
            continue
        p = (((code * C) % M) >> 32) % s4
        if not (summary[midbytes + (p >> 3)] >> (p & 7)) & 1:
            return False
        if prev_rare and s5 > 0:
            c5 = int.from_bytes(query[i - 1:i + N], "little")
            q = (((c5 * C2) % M) >> 32) % s5
            if not (summary[off5 + (q >> 3)] >> (q & 7)) & 1:
                return False
        prev_rare = True
    return True
# EVOLVE-BLOCK-END