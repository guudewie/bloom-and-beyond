# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 4
THRESHOLD = 0.99
MID4 = 15000
MID8 = 16000
CONST = 0x9E3779B97F4A7C15
M64 = (1 << 64) - 1


def codes4(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - 3, 0)
    codes = np.zeros(w, dtype=np.uint32)
    for j in range(4):
        codes |= buf[j:j + w].astype(np.uint32) << np.uint32(8 * j)
    return codes


def codes8(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - 7, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(8):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def sample8(c):
    return ((c * np.uint64(CONST)) >> np.uint64(61)) == 0


def merge(acc, part):
    g, c = np.unique(np.concatenate(part), return_counts=True)
    if acc is None:
        return g, c.astype(np.int64)
    allg = np.concatenate([acc[0], g])
    allc = np.concatenate([acc[1], c])
    ug, inv = np.unique(allg, return_inverse=True)
    return ug, np.bincount(inv, weights=allc).astype(np.int64)


def train(partitions) -> bytes:
    s4, s8 = [], []
    a4 = a8 = None
    n = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        n += 1
        s4.append(np.unique(codes4(text)))
        c8 = codes8(text)
        s8.append(np.unique(c8[sample8(c8)]))
        if len(s4) >= 100:
            a4 = merge(a4, s4)
            a8 = merge(a8, s8)
            s4, s8 = [], []
    if s4:
        a4 = merge(a4, s4)
        a8 = merge(a8, s8)
    grams, counts = a4
    thr = math.ceil(THRESHOLD * n)
    stop = grams[counts >= thr]
    rest = counts < thr
    g2, c2 = grams[rest], counts[rest]
    mid = np.sort(g2[np.argsort(-c2, kind="stable")[:MID4]])
    g8, c8 = a8
    ok = (c8 >= max(2, int(0.02 * n))) & (c8 <= int(0.75 * n))
    g8, c8 = g8[ok], c8[ok]
    mid8 = np.sort(g8[np.argsort(-c8, kind="stable")[:MID8]])
    head = np.array([len(stop), len(mid), len(mid8)], dtype="<u4")
    return (head.tobytes() + stop.astype("<u4").tobytes() + mid.astype("<u4").tobytes()
            + mid8.astype("<u8").tobytes())


def parse(shared):
    if not shared:
        z = np.zeros(0, np.uint32)
        return z, z, np.zeros(0, np.uint64)
    ns, nm, n8 = [int(x) for x in np.frombuffer(shared[:12], dtype="<u4")]
    stop = np.frombuffer(shared, dtype="<u4", count=ns, offset=12).astype(np.uint32)
    mid = np.frombuffer(shared, dtype="<u4", count=nm, offset=12 + 4 * ns).astype(np.uint32)
    mid8 = np.frombuffer(shared, dtype="<u8", count=n8,
                         offset=12 + 4 * ns + 4 * nm).astype(np.uint64)
    return stop, mid, mid8


def member(sorted_arr, codes):
    if len(sorted_arr) == 0:
        return np.zeros(len(codes), bool), np.zeros(len(codes), np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    stop, mid, mid8 = parse(shared)
    mb = (len(mid) + 7) // 8
    m8b = (len(mid8) + 7) // 8
    size = (total - mb - m8b) * 8
    codes = np.unique(codes4(text))
    isstop, _ = member(stop, codes)
    codes = codes[~isstop]
    ismid, at = member(mid, codes)
    mbits = np.zeros(mb * 8, dtype=bool)
    mbits[at[ismid]] = True
    c8 = np.unique(codes8(text))
    is8, at8 = member(mid8, c8)
    m8bits = np.zeros(m8b * 8, dtype=bool)
    m8bits[at8[is8]] = True
    codes = codes[~ismid].astype(np.uint64)
    bits = np.zeros(size, dtype=bool)
    pos = ((codes * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(size)
    bits[pos.astype(np.int64)] = True
    return (np.packbits(mbits, bitorder="little").tobytes()
            + np.packbits(m8bits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, mid, mid8 = parse(shared)
        mb = (len(mid) + 7) // 8
        m8b = (len(mid8) + 7) // 8
        size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - mb - m8b) * 8
        c = (frozenset(stop.tolist()), {g: i for i, g in enumerate(mid.tolist())},
             {g: i for i, g in enumerate(mid8.tolist())}, mb, m8b, size)
        _CACHE[shared] = c
    stop, mid, mid8, mb, m8b, size = c
    L = len(query)
    for i in range(L - 7):
        j = mid8.get(int.from_bytes(query[i:i + 8], "little"))
        if j is not None:
            if not (summary[mb + (j >> 3)] >> (j & 7)) & 1:
                return False
    off = mb + m8b
    for i in range(L - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        j = mid.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * CONST) & M64) >> 32) % size
        if not (summary[off + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END
