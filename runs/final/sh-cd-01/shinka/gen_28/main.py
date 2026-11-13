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
LOW = 0.15
MAXC = 20000
PAIRMAX = 1200
RAREFRAC = 0.6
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


def build(text: bytes, shared: bytes) -> bytes:
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    stop, common = _split(shared)
    cbytes = (len(common) + 7) // 8
    size = (total - 4 - cbytes) * 8
    allc = codes_of(text)
    codes = np.unique(allc)
    ins, _ = _member(stop, codes)
    codes = codes[~ins]
    inc, at = _member(common, codes)
    cbits = np.zeros(cbytes * 8, dtype=bool)
    cbits[at[inc]] = True
    codes = codes[~inc]
    rthr = 65535
    cap = int(size * RAREFRAC)
    if len(codes) > cap:
        rh = (codes * np.uint64(C2)) >> np.uint64(48)
        rthr = int(np.sort(rh)[cap - 1])
        codes = codes[rh <= np.uint64(rthr)]
    bits = np.zeros(size, dtype=bool)
    pos = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
    bits[pos.astype(np.int64)] = True
    # pairs of adjacent common grams (5-grams)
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
            sel = pk[h <= np.uint64(thr)]
            p2 = ((sel * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
            bits[p2.astype(np.int64)] = True
    return (thr.to_bytes(2, "little") + rthr.to_bytes(2, "little")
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
    size = (total - 4 - cbytes) * 8
    thr = summary[0] | (summary[1] << 8)
    rthr = summary[2] | (summary[3] << 8)
    base = 4 + cbytes
    prev = None
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            prev = None
            continue
        idx = cmap.get(code)
        if idx is not None:
            if not (summary[4 + (idx >> 3)] >> (idx & 7)) & 1:
                return False
            if prev is not None:
                pk = prev | ((code >> 24) << 32)
                if ((pk * C2) & M64) >> 48 <= thr:
                    p = (((pk * C1) & M64) >> 32) % size
                    if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
                        return False
            prev = code
            continue
        prev = None
        if ((code * C2) & M64) >> 48 > rthr:
            continue
        p = (((code * C1) & M64) >> 32) % size
        if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END