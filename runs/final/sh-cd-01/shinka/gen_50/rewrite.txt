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
M64 = (1 << 64) - 1


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)) for i, t in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    n = len(sampled)
    hi = math.ceil(THRESHOLD * n)
    stop = grams[counts >= hi]
    m = (counts < hi) & (counts >= LOW * n)
    cg, cc = grams[m], counts[m]
    common = np.sort(cg[np.argsort(-cc, kind="stable")[:MAXC]])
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


def _layout(shared, ncommon):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    cbytes = (ncommon + 7) // 8
    return cbytes, (total - 2 - cbytes) * 8


def build(text: bytes, shared: bytes) -> bytes:
    stop, common = _split(shared)
    cbytes, size = _layout(shared, len(common))
    allc = codes_of(text)
    codes = np.unique(allc)
    ins, _ = _member(stop, codes)
    codes = codes[~ins]
    inc, at = _member(common, codes)
    cbits = np.zeros(cbytes * 8, dtype=bool)
    cbits[at[inc]] = True
    codes = codes[~inc]
    bits = np.zeros(size, dtype=bool)
    pos = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
    bits[pos.astype(np.int64)] = True
    thr = 65535
    if len(allc) > 1:
        isc, _ = _member(common, allc)
        both = isc[:-1] & isc[1:]
        pk = np.unique(allc[:-1][both] | ((allc[1:][both] >> np.uint64(24)) << np.uint64(32)))
        if len(pk):
            h = (pk * np.uint64(C2)) >> np.uint64(48)
            if len(pk) > PAIRMAX:
                thr = int(np.sort(h)[PAIRMAX - 1])
            sel = pk[h <= np.uint64(thr)]
            p2 = ((sel * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
            bits[p2.astype(np.int64)] = True
    return (thr.to_bytes(2, "little") + np.packbits(cbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_SH = {}
_PLANS = {}


def _plan(query, shared):
    key = (query, shared)
    p = _PLANS.get(key)
    if p is not None:
        return p
    if shared not in _SH:
        s, c = _split(shared)
        cb, size = _layout(shared, len(c))
        _SH[shared] = (frozenset(s.tolist()), {g: i for i, g in enumerate(c.tolist())}, cb, size)
    stop, cmap, cbytes, size = _SH[shared]
    base = 2 + cbytes
    fixed = set()   # (byte offset, mask) always checked
    pairs = set()   # (hash16, byte offset, mask) checked if hash<=thr
    prev = None
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            prev = None
            continue
        idx = cmap.get(code)
        if idx is not None:
            fixed.add((2 + (idx >> 3), 1 << (idx & 7)))
            if prev is not None:
                pk = prev | ((code >> 24) << 32)
                h = ((pk * C2) & M64) >> 48
                q = (((pk * C1) & M64) >> 32) % size
                pairs.add((h, base + (q >> 3), 1 << (q & 7)))
            prev = code
            continue
        prev = None
        q = (((code * C1) & M64) >> 32) % size
        fixed.add((base + (q >> 3), 1 << (q & 7)))
    p = (tuple(fixed), tuple(sorted(pairs)))
    if len(_PLANS) > 5000:
        _PLANS.clear()
    _PLANS[key] = p
    return p


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    fixed, pairs = _plan(query, shared)
    for off, m in fixed:
        if not summary[off] & m:
            return False
    if pairs:
        thr = summary[0] | (summary[1] << 8)
        for h, off, m in pairs:
            if h > thr:
                break
            if not summary[off] & m:
                return False
    return True
# EVOLVE-BLOCK-END