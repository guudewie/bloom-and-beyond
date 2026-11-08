# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 5
N = 4
STOP_T = 0.97
DICT_T = 0.25
DICT_MAX = 24000
CONST = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - N + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)).astype(np.uint32)
               for i, t in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    n = len(sampled)
    df = counts / max(n, 1)
    stop = np.sort(grams[df >= STOP_T])
    cand = np.where((df < STOP_T) & (df >= DICT_T))[0]
    cand = cand[np.argsort(-df[cand], kind="stable")][:DICT_MAX]
    dic = np.sort(grams[cand])
    hdr = np.array([len(stop), len(dic)], dtype="<u4").tobytes()
    return hdr + stop.astype("<u4").tobytes() + dic.astype("<u4").tobytes()


_CACHE = {}


def parse(shared):
    key = len(shared)
    if key in _CACHE:
        return _CACHE[key]
    if len(shared) < 8:
        r = (np.zeros(0, np.uint64), np.zeros(0, np.uint64), frozenset(), {})
    else:
        ns, nd = np.frombuffer(shared[:8], dtype="<u4").tolist()
        stop = np.frombuffer(shared[8:8 + 4 * ns], dtype="<u4").astype(np.uint64)
        dic = np.frombuffer(shared[8 + 4 * ns:8 + 4 * ns + 4 * nd], dtype="<u4").astype(np.uint64)
        r = (stop, dic, frozenset(stop.tolist()),
             {c: i for i, c in enumerate(dic.tolist())})
    _CACHE[key] = r
    return r


def total_bytes(shared):
    return BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)


def member(arr, codes):
    if len(arr) == 0:
        return np.zeros(len(codes), bool), np.zeros(len(codes), np.int64)
    at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
    return arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, dic, _, _ = parse(shared)
    nd = len(dic)
    total = total_bytes(shared)
    codes = np.unique(codes_of(text))
    ins, _ = member(stop, codes)
    codes = codes[~ins]
    ind, at = member(dic, codes)
    present = np.unique(at[ind]).astype(np.int64)
    dbytes = (nd + 7) // 8
    absent = np.setdiff1d(np.arange(nd, dtype=np.int64), present)
    opts = [(dbytes, 0), (3 + 2 * len(absent) - 1, 1), (3 + 2 * len(present) - 1, 2)]
    _, mode = min(opts)
    if mode == 0:
        dbits = np.zeros(dbytes * 8, dtype=bool)
        dbits[present] = True
        head = bytes([0]) + np.packbits(dbits, bitorder="little").tobytes()
    else:
        lst = absent if mode == 1 else present
        head = (bytes([mode]) + len(lst).to_bytes(2, "little")
                + lst.astype("<u2").tobytes())
    bbytes = total - len(head)
    if bbytes < 1:
        bbytes = 1
    bsize = bbytes * 8
    rest = codes[~ind]
    bits = np.zeros(bsize, dtype=bool)
    if len(rest):
        pos = ((rest * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(bsize)
        bits[pos.astype(np.int64)] = True
    return head + np.packbits(bits, bitorder="little").tobytes()


def _inlist(summary, k, j):
    lo, hi = 0, k
    while lo < hi:
        mid = (lo + hi) >> 1
        o = 3 + 2 * mid
        v = summary[o] | (summary[o + 1] << 8)
        if v < j:
            lo = mid + 1
        elif v > j:
            hi = mid
        else:
            return True
    return False


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if len(query) < N:
        return True
    stop, dic, stopset, dmap = parse(shared)
    nd = len(dic)
    mode = summary[0]
    if mode == 0:
        off = 1 + (nd + 7) // 8
        k = 0
    else:
        k = summary[1] | (summary[2] << 8)
        off = 3 + 2 * k
    bsize = (len(summary) - off) * 8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stopset:
            continue
        j = dmap.get(code)
        if j is not None:
            if mode == 0:
                if not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                    return False
            elif mode == 1:
                if _inlist(summary, k, j):
                    return False
            else:
                if not _inlist(summary, k, j):
                    return False
            continue
        if bsize <= 0:
            continue
        p = (((code * CONST) % (1 << 64)) >> 32) % bsize
        if not (summary[off + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END
