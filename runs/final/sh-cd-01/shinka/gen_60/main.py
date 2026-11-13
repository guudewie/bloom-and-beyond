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
LOW = 0.12
MAXC = 20000
PAIRMAX = 1800
M64 = (1 << 64) - 1


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - N + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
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


def _layout(shared, ncommon):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    cbytes = (ncommon + 7) // 8
    return cbytes, (total - 2 - cbytes) * 8


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, common = _split(shared)
    cbytes, size = _layout(shared, len(common))
    allc = codes_of(text)
    codes = np.unique(allc)
    codes = codes[~_member(stop, codes)[0]]
    inc, at = _member(common, codes)
    cbits = np.zeros(cbytes * 8, dtype=bool)
    cbits[at[inc]] = True
    codes = codes[~inc]
    bits = np.zeros(size, dtype=bool)
    bits[(((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)).astype(np.int64)] = True
    thr = 65535
    if len(allc) > 1 and len(common):
        isc, _ = _member(common, allc)
        both = isc[:-1] & isc[1:]
        pk = np.unique(allc[:-1][both] | ((allc[1:][both] >> np.uint64(24)) << np.uint64(32)))
        if len(pk):
            h = (pk * np.uint64(C2)) >> np.uint64(48)
            if len(pk) > PAIRMAX:
                thr = int(np.sort(h)[PAIRMAX - 1])
            sel = pk[h <= np.uint64(thr)]
            bits[(((sel * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)).astype(np.int64)] = True
    return (thr.to_bytes(2, "little") + np.packbits(cbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}
_QCACHE = {}


def _ctx(shared):
    c = _CACHE.get(shared)
    if c is None:
        s, cm = _split(shared)
        cbytes, size = _layout(shared, len(cm))
        c = (frozenset(s.tolist()), {g: i for i, g in enumerate(cm.tolist())}, cbytes, size)
        _CACHE[shared] = c
    return c


def _probes(query, ctx):
    # returns list of (byte_index, bit, pair_hash_or_-1); byte_index relative to summary
    stop, cmap, cbytes, size = ctx
    base = 2 + cbytes
    out = []
    prev = None
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            prev = None
            continue
        idx = cmap.get(code)
        if idx is not None:
            out.append((2 + (idx >> 3), idx & 7, -1))
            if prev is not None:
                pk = prev | ((code >> 24) << 32)
                p = (((pk * C1) & M64) >> 32) % size
                out.append((base + (p >> 3), p & 7, ((pk * C2) & M64) >> 48))
            prev = code
            continue
        prev = None
        p = (((code * C1) & M64) >> 32) % size
        out.append((base + (p >> 3), p & 7, -1))
    return out


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    key = (shared, query)
    pr = _QCACHE.get(key)
    if pr is None:
        if len(_QCACHE) > 5000:
            _QCACHE.clear()
        pr = _probes(query, _ctx(shared))
        _QCACHE[key] = pr
    thr = summary[0] | (summary[1] << 8)
    for b, bit, ph in pr:
        if ph > thr:
            continue
        if not (summary[b] >> bit) & 1:
            return False
    return True
# EVOLVE-BLOCK-END