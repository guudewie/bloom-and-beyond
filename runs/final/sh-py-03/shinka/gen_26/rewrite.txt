# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
C1 = 0x9E3779B97F4A7C15
C2 = 0xC2B2AE3D27D4EB4F
MAXDICT = 22000
E8BYTES = 2000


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
    n = len(sampled)
    stop = grams[counts >= math.ceil(THRESHOLD * n)]
    mid = (counts < math.ceil(THRESHOLD * n)) & (counts >= math.ceil(0.2 * n))
    mg, mc = grams[mid], counts[mid]
    if len(mg) > MAXDICT:
        mg = mg[np.argsort(-mc, kind="stable")[:MAXDICT]]
    mg = np.sort(mg)
    head = np.array([len(stop)], dtype="<u4").tobytes()
    return head + stop.astype("<u4").tobytes() + mg.astype("<u4").tobytes()


def _parse(shared):
    if not shared:
        return np.zeros(0, np.uint64), np.zeros(0, np.uint64)
    ns = int(np.frombuffer(shared[:4], dtype="<u4")[0])
    arr = np.frombuffer(shared[4:], dtype="<u4").astype(np.uint64)
    return arr[:ns], arr[ns:]


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0 or len(codes) == 0:
        return np.zeros(len(codes), bool), np.zeros(len(codes), np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    stop, dic = _parse(shared)
    nd = len(dic)
    e8 = E8BYTES * 8
    size = total - nd - e8
    bits = np.zeros(total, dtype=bool)
    allc = codes_of(text)
    codes = np.unique(allc)
    s, _ = _member(stop, codes)
    codes = codes[~s]
    hit, at = _member(dic, codes)
    if nd:
        bits[at[hit].astype(np.int64)] = True
    codes = codes[~hit]
    pos = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
    bits[nd + pos.astype(np.int64)] = True
    # 8-grams with rare leading 4-gram
    c8 = codes_of(text, 8)
    if len(c8):
        lead = allc[:len(c8)]
        s2, _ = _member(stop, lead)
        d2, _ = _member(dic, lead)
        c8 = np.unique(c8[~(s2 | d2)])
        p8 = ((c8 * np.uint64(C2)) >> np.uint64(32)) % np.uint64(e8)
        bits[nd + size + p8.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


_C = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _C:
        s, d = _parse(shared)
        _C[shared] = (frozenset(s.tolist()), {c: i for i, c in enumerate(d.tolist())})
    stop, dic = _C[shared]
    nd = len(dic)
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    e8 = E8BYTES * 8
    size = total - nd - e8
    M = (1 << 64) - 1
    L = len(query)
    for i in range(L - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = dic.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = nd + (((code * C1) & M) >> 32) % size
        if not (summary[p >> 3] >> (p & 7)) & 1:
            return False
        if i + 8 <= L:
            c8 = int.from_bytes(query[i:i + 8], "little")
            p = nd + size + (((c8 * C2) & M) >> 32) % e8
            if not (summary[p >> 3] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END