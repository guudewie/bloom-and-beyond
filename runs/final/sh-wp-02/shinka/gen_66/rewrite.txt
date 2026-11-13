# EVOLVE-BLOCK-START
import math
import zlib

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.95
MAXDICT = 80000
CONST = 0x9E3779B97F4A7C15
MINBLOOM = 256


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
    del sampled
    n = max(1, sum(1 for _ in ()) or 0)
    # number of sampled partitions = max count bound; recompute safely
    n = int(counts.max()) if len(counts) else 1
    hi = math.ceil(THRESHOLD * n)
    stop = np.sort(grams[counts >= hi])
    rest = counts < hi
    g2, c2 = grams[rest], counts[rest]
    order = np.argsort(-c2, kind="stable")[:MAXDICT]
    dic = g2[order]  # frequency order, not sorted
    return (np.array([len(stop)], dtype="<u4").tobytes()
            + stop.astype("<u8").tobytes() + dic.astype("<u8").tobytes())


def _parse(shared):
    if not shared:
        return np.zeros(0, np.uint64), np.zeros(0, np.uint64)
    ns = int(np.frombuffer(shared[:4], dtype="<u4")[0])
    arr = np.frombuffer(shared[4:], dtype="<u8")
    return arr[:ns], arr[ns:]


def _hpos(codes, size):
    return (((codes * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(size)).astype(np.int64)


def build(text: bytes, shared: bytes = b"") -> bytes:
    stop, dic = _parse(shared)
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    nd = len(dic)
    idx = np.full(len(codes), -1, dtype=np.int64)
    if nd and len(codes):
        order = np.argsort(dic, kind="stable")
        sd = dic[order]
        at = np.minimum(np.searchsorted(sd, codes), nd - 1)
        hit = sd[at] == codes
        idx[hit] = order[at[hit]]
    k = nd
    while True:
        bits = np.zeros(k, dtype=bool)
        inside = (idx >= 0) & (idx < k)
        bits[idx[inside]] = True
        comp = zlib.compress(np.packbits(bits, bitorder="little").tobytes(), 9)
        if 6 + len(comp) + MINBLOOM <= total or k == 0:
            break
        k = int(k * 0.9)
    if k == 0:
        comp = b""
    bbytes = total - 6 - len(comp)
    size = bbytes * 8
    bl = np.zeros(size, dtype=bool)
    outside = codes[~((idx >= 0) & (idx < k))]
    if len(outside):
        bl[_hpos(outside, size)] = True
    return (k.to_bytes(4, "little") + len(comp).to_bytes(2, "little") + comp
            + np.packbits(bl, bitorder="little").tobytes())


_STATE = {"shared": None}
_SCACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes = b"") -> bool:
    if len(query) < N:
        return True
    if _STATE["shared"] is not shared and _STATE["shared"] != shared:
        stop, dic = _parse(shared)
        _STATE["shared"] = shared
        _STATE["stop"] = frozenset(stop.tolist())
        _STATE["dic"] = {c: i for i, c in enumerate(dic.tolist())}
        _SCACHE.clear()
    dec = _SCACHE.get(summary)
    if dec is None:
        k = int.from_bytes(summary[:4], "little")
        cl = int.from_bytes(summary[4:6], "little")
        dbits = zlib.decompress(summary[6:6 + cl]) if cl else b""
        bloom = summary[6 + cl:]
        dec = (k, dbits, bloom, len(bloom) * 8)
        _SCACHE[summary] = dec
    k, dbits, bloom, size = dec
    stop = _STATE["stop"]
    dic = _STATE["dic"]
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = dic.get(code)
        if j is not None and j < k:
            if not (dbits[j >> 3] >> (j & 7)) & 1:
                return False
        else:
            p = (((code * CONST) % (1 << 64)) >> 32) % size
            if not (bloom[p >> 3] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END