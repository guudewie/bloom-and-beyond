# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
THRESHOLD = 0.9
MID = 0.4
F_LO = 0.4
F_HI = 0.97
CAND_N = 40
CAND_MIN = 8
CONST = 0x9E3779B97F4A7C15


def codes_of(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = []
    early5 = []
    cand = None
    cnt5 = None
    ns = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        ns += 1
        sampled.append(np.unique(codes_of(text, 4)))
        u5 = np.unique(codes_of(text, 5))
        if cand is None:
            early5.append(u5)
            if len(early5) == CAND_N:
                g, c = np.unique(np.concatenate(early5), return_counts=True)
                cand = g[c >= CAND_MIN]
                cnt5 = np.zeros(len(cand), dtype=np.int64)
                for e in early5:
                    if len(cand):
                        at = np.minimum(np.searchsorted(cand, e), len(cand) - 1)
                        cnt5[at[cand[at] == e]] += 1
                early5 = None
        else:
            if len(cand):
                at = np.minimum(np.searchsorted(cand, u5), len(cand) - 1)
                cnt5[at[cand[at] == u5]] += 1
    if cand is None:
        g, c = np.unique(np.concatenate(early5), return_counts=True) if early5 else (np.zeros(0, np.uint64), np.zeros(0))
        cand, cnt5 = g, c
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = math.ceil(THRESHOLD * ns)
    stop = grams[counts >= hi]
    mid = grams[(counts < hi) & (counts >= math.ceil(MID * ns))]
    five = cand[(cnt5 >= math.ceil(F_LO * ns)) & (cnt5 < math.ceil(F_HI * ns))]
    head = np.array([len(stop), len(mid), len(five)], dtype="<u8")
    return (head.tobytes() + stop.astype("<u8").tobytes() + mid.astype("<u8").tobytes()
            + np.sort(five).astype("<u8").tobytes())


def split_shared(shared):
    if not shared:
        z = np.zeros(0, dtype="<u8")
        return z, z, z
    arr = np.frombuffer(shared, dtype="<u8")
    a, b, c = int(arr[0]), int(arr[1]), int(arr[2])
    return arr[3:3 + a], arr[3 + a:3 + a + b], arr[3 + a + b:3 + a + b + c]


def build(text: bytes, shared: bytes) -> bytes:
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    stop, mid, five = split_shared(shared)
    nbits = len(mid) + len(five)
    mbytes = (nbits + 7) // 8
    size = (total - mbytes) * 8
    codes = np.unique(codes_of(text, 4))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    mbits = np.zeros(mbytes * 8, dtype=bool)
    if len(mid) and len(codes):
        at = np.minimum(np.searchsorted(mid, codes), len(mid) - 1)
        hit = mid[at] == codes
        mbits[at[hit]] = True
        codes = codes[~hit]
    if len(five):
        c5 = np.unique(codes_of(text, 5))
        if len(c5):
            at = np.minimum(np.searchsorted(five, c5), len(five) - 1)
            hit = five[at] == c5
            mbits[len(mid) + at[hit]] = True
    prefix = np.packbits(mbits, bitorder="little").tobytes()
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        positions = ((codes * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return prefix + np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        s, m, f = split_shared(shared)
        nm = len(m)
        _CACHE[shared] = (frozenset(s.tolist()),
                          {c: i for i, c in enumerate(m.tolist())},
                          {c: nm + i for i, c in enumerate(f.tolist())},
                          (nm + len(f) + 7) // 8)
    stop, midmap, fivemap, mbytes = _CACHE[shared]
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    size = (total - mbytes) * 8
    L = len(query)
    if fivemap:
        for i in range(L - 4):
            idx = fivemap.get(int.from_bytes(query[i:i + 5], "little"))
            if idx is not None and not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
    for i in range(L - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        idx = midmap.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        position = (((code * CONST) % (1 << 64)) >> 32) % size
        if not (summary[mbytes + (position >> 3)] >> (position & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END