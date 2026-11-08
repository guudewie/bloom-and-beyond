# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 2
N = 4
THRESHOLD = 0.99
MID = 27000
CONST = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - N + 1, 0)
    codes = np.zeros(w, dtype=np.uint32)
    for j in range(N):
        codes |= buf[j:j + w].astype(np.uint32) << np.uint32(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = []
    acc_g = None
    acc_c = None
    n = 0
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)))
            n += 1
            if len(sampled) >= 200:
                g, c = np.unique(np.concatenate(sampled), return_counts=True)
                sampled = []
                if acc_g is None:
                    acc_g, acc_c = g, c
                else:
                    allg = np.concatenate([acc_g, g])
                    allc = np.concatenate([acc_c, c])
                    acc_g, inv = np.unique(allg, return_inverse=True)
                    acc_c = np.bincount(inv, weights=allc).astype(np.int64)
    if sampled:
        g, c = np.unique(np.concatenate(sampled), return_counts=True)
        if acc_g is None:
            acc_g, acc_c = g, c
        else:
            allg = np.concatenate([acc_g, g])
            allc = np.concatenate([acc_c, c])
            acc_g, inv = np.unique(allg, return_inverse=True)
            acc_c = np.bincount(inv, weights=allc).astype(np.int64)
    grams, counts = acc_g, acc_c
    thr = math.ceil(THRESHOLD * n)
    stop = grams[counts >= thr]
    rest = counts < thr
    g2, c2 = grams[rest], counts[rest]
    order = np.argsort(-c2, kind="stable")[:MID]
    mid = np.sort(g2[order])
    head = np.array([len(stop), len(mid)], dtype="<u4")
    return head.tobytes() + stop.astype("<u4").tobytes() + mid.astype("<u4").tobytes()


def parse(shared):
    if not shared:
        return np.zeros(0, np.uint32), np.zeros(0, np.uint32)
    ns, nm = np.frombuffer(shared[:8], dtype="<u4")
    ns, nm = int(ns), int(nm)
    stop = np.frombuffer(shared, dtype="<u4", count=ns, offset=8).astype(np.uint32)
    mid = np.frombuffer(shared, dtype="<u4", count=nm, offset=8 + 4 * ns).astype(np.uint32)
    return stop, mid


def member(sorted_arr, codes):
    if len(sorted_arr) == 0:
        return np.zeros(len(codes), bool), np.zeros(len(codes), np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    stop, mid = parse(shared)
    mbytes = (len(mid) + 7) // 8
    size = (total - mbytes) * 8
    codes = np.unique(codes_of(text))
    isstop, _ = member(stop, codes)
    codes = codes[~isstop]
    ismid, at = member(mid, codes)
    mbits = np.zeros(mbytes * 8, dtype=bool)
    mbits[at[ismid]] = True
    codes = codes[~ismid].astype(np.uint64)
    bits = np.zeros(size, dtype=bool)
    pos = ((codes * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(size)
    bits[pos.astype(np.int64)] = True
    return (np.packbits(mbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, mid = parse(shared)
        c = (frozenset(stop.tolist()), {g: i for i, g in enumerate(mid.tolist())},
             (len(mid) + 7) // 8)
        _CACHE[shared] = c
    stop, mid, mbytes = c
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - mbytes) * 8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = mid.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * CONST) % (1 << 64)) >> 32) % size
        if not (summary[mbytes + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END
