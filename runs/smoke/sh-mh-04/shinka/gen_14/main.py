# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
STOP_T = 0.97
DICT_T = 0.22
DICT_MAX = 28000
CONST = 0x9E3779B97F4A7C15
B8 = 1800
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
    df = counts / max(n, 1)
    stop = np.sort(grams[df >= STOP_T])
    cand = np.where((df < STOP_T) & (df >= DICT_T))[0]
    cand = cand[np.argsort(-df[cand], kind="stable")][:DICT_MAX]
    dic = np.sort(grams[cand])
    hdr = np.array([len(stop), len(dic)], dtype="<u4").tobytes()
    return hdr + stop.astype("<u4").tobytes() + dic.astype("<u4").tobytes()


_CACHE = {}


def parse(shared):
    if shared in _CACHE:
        return _CACHE[shared]
    if len(shared) < 8:
        r = (np.zeros(0, np.uint64), np.zeros(0, np.uint64), frozenset(), {})
    else:
        ns, nd = np.frombuffer(shared[:8], dtype="<u4").tolist()
        stop = np.frombuffer(shared[8:8 + 4 * ns], dtype="<u4").astype(np.uint64)
        dic = np.frombuffer(shared[8 + 4 * ns:8 + 4 * ns + 4 * nd], dtype="<u4").astype(np.uint64)
        r = (stop, dic, frozenset(stop.tolist()),
             {c: i for i, c in enumerate(dic.tolist())})
    _CACHE[shared] = r
    return r


def sizes(shared, nd):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    dbytes = (nd + 7) // 8
    return dbytes, (total - dbytes - B8) * 8


def member(arr, codes):
    if len(arr) == 0:
        return np.zeros(len(codes), bool), np.zeros(len(codes), np.int64)
    at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
    return arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, dic, _, _ = parse(shared)
    dbytes, bsize = sizes(shared, len(dic))
    allc = codes_of(text)
    b8 = np.zeros(B8 * 8, dtype=bool)
    if len(allc) > 4:
        fs, _ = member(stop, allc)
        fd, _ = member(dic, allc)
        f = fs | fd
        ok = f[:-4] & f[4:]
        g = allc[:-4][ok] | (allc[4:][ok] << np.uint64(32))
        h = g * np.uint64(CONST)
        sel = (h >> np.uint64(61)) == 0
        p8 = ((h[sel] >> np.uint64(20)) % np.uint64(B8 * 8)).astype(np.int64)
        b8[p8] = True
    codes = np.unique(allc)
    ins, _ = member(stop, codes)
    codes = codes[~ins]
    ind, at = member(dic, codes)
    dbits = np.zeros(dbytes * 8, dtype=bool)
    dbits[at[ind]] = True
    rest = codes[~ind]
    bits = np.zeros(bsize, dtype=bool)
    pos = ((rest * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(bsize)
    bits[pos.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes()
            + np.packbits(b8, bitorder="little").tobytes())


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    stop, dic, stopset, dmap = parse(shared)
    dbytes, bsize = sizes(shared, len(dic))
    freq = []
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stopset:
            freq.append(code)
            continue
        freq.append(code if code in dmap else None)
    base8 = dbytes + bsize // 8
    for i in range(len(freq) - 4):
        a, b = freq[i], freq[i + 4]
        if a is None or b is None:
            continue
        h = ((a | (b << 32)) * CONST) & M64
        if (h >> 61) != 0:
            continue
        p = (h >> 20) % (B8 * 8)
        if not (summary[base8 + (p >> 3)] >> (p & 7)) & 1:
            return False
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stopset:
            continue
        j = dmap.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * CONST) % (1 << 64)) >> 32) % bsize
        if not (summary[dbytes + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END