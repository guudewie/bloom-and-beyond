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
C3 = 0xD6E8FEB86659FD93
LOW = 0.15
MAXC = 16000
PAIRMAX = 1200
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
    n = len(sampled)
    stop = grams[counts >= math.ceil(THRESHOLD * n)]
    m = (counts < math.ceil(THRESHOLD * n)) & (counts >= LOW * n)
    cg, cc = grams[m], counts[m]
    order = np.argsort(-cc, kind="stable")[:MAXC]
    common = np.sort(cg[order])
    head = np.array([len(stop)], dtype=np.uint64)
    return np.concatenate([head, stop, common]).astype("<u4").tobytes()


def _split(shared):
    arr = np.frombuffer(shared, dtype="<u4").astype(np.uint64)
    if len(arr) == 0:
        return arr, arr
    ns = int(arr[0])
    return arr[1:1 + ns], arr[1 + ns:]


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0 or len(codes) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def _pos(keys, size):
    p = ((keys * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
    return p.astype(np.int64)


def _pos2(keys, p1):
    d = (((keys * np.uint64(C3)) >> np.uint64(58)) & np.uint64(7)).astype(np.int64)
    return (p1 & ~7) | ((p1 + 1 + d % 7) & 7)


def build(text: bytes, shared: bytes) -> bytes:
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    stop, common = _split(shared)
    cbytes = (len(common) + 7) // 8
    size = (total - 3 - cbytes) * 8
    allc = codes_of(text)
    codes = np.unique(allc)
    ins, _ = _member(stop, codes)
    codes = codes[~ins]
    inc, at = _member(common, codes)
    cbits = np.zeros(cbytes * 8, dtype=bool)
    cbits[at[inc]] = True
    codes = codes[~inc]
    keys = [codes]
    thr = 65535
    if len(allc) > 1:
        isc, _ = _member(common, allc)
        both = isc[:-1] & isc[1:]
        a = allc[:-1][both]
        b = allc[1:][both]
        pk = np.unique((a | ((b >> np.uint64(24)) << np.uint64(32))))
        if len(pk):
            h = (pk * np.uint64(C2)) >> np.uint64(48)
            if len(pk) > PAIRMAX:
                thr = int(np.sort(h)[PAIRMAX - 1])
            keys.append(pk[h <= np.uint64(thr)])
    allk = np.concatenate(keys) if keys else np.zeros(0, dtype=np.uint64)
    nk = len(allk)
    # choose k=1 or blocked k=2 by expected FP
    f1 = 1 - math.exp(-nk / size) if size else 1
    f2 = 1 - math.exp(-2 * nk / size) if size else 1
    k = 2 if f2 * f2 < f1 else 1
    bits = np.zeros(size, dtype=bool)
    if nk:
        p1 = _pos(allk, size)
        bits[p1] = True
        if k == 2:
            bits[_pos2(allk, p1)] = True
    return (bytes([k]) + thr.to_bytes(2, "little")
            + np.packbits(cbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        s, c = _split(shared)
        _STOP_SETS[shared] = (frozenset(s.tolist()),
                              {g: i for i, g in enumerate(c.tolist())},
                              (len(c) + 7) // 8)
    stop, cmap, cbytes = _STOP_SETS[shared]
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    size = (total - 3 - cbytes) * 8
    k = summary[0]
    thr = summary[1] | (summary[2] << 8)
    base = 3 + cbytes

    def chk(key):
        p = (((key * C1) & M64) >> 32) % size
        if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
            return False
        if k == 2:
            d = (((key * C3) & M64) >> 58) & 7
            q = (p & ~7) | ((p + 1 + d % 7) & 7)
            if not (summary[base + (q >> 3)] >> (q & 7)) & 1:
                return False
        return True

    prev = None
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            prev = None
            continue
        idx = cmap.get(code)
        if idx is not None:
            if not (summary[3 + (idx >> 3)] >> (idx & 7)) & 1:
                return False
            if prev is not None:
                pk = prev | ((code >> 24) << 32)
                if ((pk * C2) & M64) >> 48 <= thr:
                    if not chk(pk):
                        return False
            prev = code
            continue
        prev = None
        if not chk(code):
            return False
    return True
# EVOLVE-BLOCK-END