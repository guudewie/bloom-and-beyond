# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
K = 1
THRESHOLD = 0.97
DLOW = 0.12
DMAX = 28000
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


S5LOW = 0.30
TAG = np.uint64(1 << 40)


def stop_pairs(c4, stop):
    if len(c4) < 2 or not len(stop):
        return np.zeros(0, np.uint64)
    a, b = c4[:-1], c4[1:]
    ia = np.minimum(np.searchsorted(stop, a), len(stop) - 1)
    ib = np.minimum(np.searchsorted(stop, b), len(stop) - 1)
    m = (stop[ia] == a) & (stop[ib] == b)
    return np.unique(a[m] | ((b[m] >> np.uint64(24)) << np.uint64(32)))


def train(partitions) -> bytes:
    sampled = []
    texts = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)))
        if i % 20 == 0:
            texts.append(bytes(text))
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    stopm = counts >= math.ceil(THRESHOLD * len(sampled))
    stop = grams[stopm]
    mid = (~stopm) & (counts >= math.ceil(DLOW * len(sampled)))
    mg, mc = grams[mid], counts[mid]
    if len(mg) > DMAX:
        mg = mg[np.argsort(-mc, kind="stable")[:DMAX]]
    mg = np.sort(mg)
    parts = [stop_pairs(codes_of(t), stop) for t in texts]
    s5 = np.zeros(0, np.uint64)
    if parts:
        g5, n5 = np.unique(np.concatenate(parts), return_counts=True)
        s5 = np.sort(g5[n5 >= max(1, math.ceil(S5LOW * len(parts)))])
    return (np.array([len(stop), len(mg), len(s5)], dtype="<u4").tobytes()
            + stop.astype("<u4").tobytes() + mg.astype("<u4").tobytes()
            + s5.astype("<u8").tobytes())


_SPLIT = {}


def split_shared(shared):
    if shared in _SPLIT:
        return _SPLIT[shared]
    if not shared:
        r = (np.zeros(0, np.uint64),) * 3
    else:
        h = np.frombuffer(shared[:12], dtype="<u4")
        ns, nd, n5 = int(h[0]), int(h[1]), int(h[2])
        arr = np.frombuffer(shared[12:12 + 4 * (ns + nd)], dtype="<u4")
        off = 12 + 4 * (ns + nd)
        r = (arr[:ns].astype(np.uint64), arr[ns:ns + nd].astype(np.uint64),
             np.frombuffer(shared[off:off + 8 * n5], dtype="<u8").astype(np.uint64))
    _SPLIT[shared] = r
    return r


def build(text: bytes, shared: bytes) -> bytes:
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    stop, dic, s5 = split_shared(shared)
    dbytes = (len(dic) + 7) // 8
    size = (total - dbytes) * 8
    c4 = codes_of(text)
    p5 = stop_pairs(c4, stop)
    if len(s5) and len(p5):
        at = np.minimum(np.searchsorted(s5, p5), len(s5) - 1)
        p5 = p5[s5[at] != p5]
    codes = np.unique(c4)
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    dbits = np.zeros(dbytes * 8, dtype=bool)
    if len(dic):
        at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
        hit = dic[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    dpart = np.packbits(dbits, bitorder="little").tobytes()
    codes = np.concatenate([codes, p5 | TAG])
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return dpart + np.packbits(bits, bitorder="little").tobytes()


_STOP_SETS = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        s, d, f = split_shared(shared)
        _STOP_SETS[shared] = (frozenset(s.tolist()),
                              {c: i for i, c in enumerate(d.tolist())},
                              (len(d) + 7) // 8, frozenset(f.tolist()))
    stop, dic, dbytes, s5 = _STOP_SETS[shared]
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    size = (total - dbytes) * 8
    if stop:
        for i in range(len(query) - 4):
            a = int.from_bytes(query[i:i + 4], "little")
            b = int.from_bytes(query[i + 1:i + 5], "little")
            if a in stop and b in stop:
                c = int.from_bytes(query[i:i + 5], "little")
                if c in s5:
                    continue
                code = c | (1 << 40)
                for constant in CONSTANTS:
                    position = (((code * constant) % (1 << 64)) >> 32) % size
                    if not (summary[dbytes + (position >> 3)] >> (position & 7)) & 1:
                        return False
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = dic.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[dbytes + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END