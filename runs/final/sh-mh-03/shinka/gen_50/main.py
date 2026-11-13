# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.97
ALLC = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
        0xD6E8FEB86659FD93, 0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53)
MIDT = 0.25
MAXMID = 26000


M6 = 8000
STEP6 = 60


def codes_of(data: bytes, n=N) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = []
    s6 = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)))
        if i % STEP6 == 0:
            s6.append(np.unique(codes_of(text, 6)))
    g6, c6 = np.unique(np.concatenate(s6), return_counts=True)
    del s6
    n6 = max(1, math.ceil(len(range(0, 10**9, 1)) and 1))
    tot6 = c6.max() if len(c6) else 1
    tot6 = max(tot6, 1)
    f6 = c6 / float(max(1, tot6))
    # approximate fraction using number of samples
    nsamp6 = None
    sel6 = None
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    nsamp6 = max(1, math.ceil(len(sampled) * STEP / STEP6))
    f6 = c6 / float(nsamp6)
    sel6 = (f6 >= 0.15) & (f6 <= 0.85)
    g6s, f6s = g6[sel6], f6[sel6]
    if len(g6s) > M6:
        g6s = g6s[np.argsort(np.abs(f6s - 0.5), kind="stable")[:M6]]
    g6s = np.sort(g6s)
    del g6, c6
    hi = math.ceil(THRESHOLD * len(sampled))
    stop = grams[counts >= hi]
    sel = (counts < hi) & (counts >= math.ceil(MIDT * len(sampled)))
    mg, mc = grams[sel], counts[sel]
    if len(mg) > MAXMID:
        mg = mg[np.argsort(-mc, kind="stable")[:MAXMID]]
    mg = np.sort(mg)
    return (np.array([len(stop), len(mg)], dtype="<u8").tobytes() + stop.astype("<u8").tobytes()
            + mg.astype("<u8").tobytes() + g6s.astype("<u8").tobytes())


def split_shared(shared):
    arr = np.frombuffer(shared, dtype="<u8")
    if len(arr) == 0:
        return arr, arr, arr
    ns = int(arr[0])
    nm = int(arr[1])
    return arr[2:2 + ns], arr[2 + ns:2 + ns + nm], arr[2 + ns + nm:]


def mid_bytes(mid):
    return (len(mid) + 7) // 8


def build(text: bytes, shared: bytes) -> bytes:
    stop, mid, m6 = split_shared(shared)
    mb = mid_bytes(mid)
    mb6 = mid_bytes(m6)
    size = (BUDGET_BYTES - 1 - mb - mb6 - math.ceil(len(shared) / PARTITIONS)) * 8
    b6 = np.zeros(mb6 * 8, dtype=bool)
    c6 = np.unique(codes_of(text, 6))
    if len(m6) and len(c6):
        at = np.minimum(np.searchsorted(m6, c6), len(m6) - 1)
        hit = m6[at] == c6
        b6[at[hit]] = True
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    midbits = np.zeros(mb * 8, dtype=bool)
    if len(mid) and len(codes):
        at = np.minimum(np.searchsorted(mid, codes), len(mid) - 1)
        hit = mid[at] == codes
        midbits[at[hit]] = True
        codes = codes[~hit]
    n = max(len(codes), 1)
    k = int(max(1, min(len(ALLC), round(size / n * 0.693))))
    bits = np.zeros(size, dtype=bool)
    for constant in ALLC[:k]:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(midbits, bitorder="little").tobytes()
            + np.packbits(b6, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        s, m, m6 = split_shared(shared)
        _STOP_SETS[shared] = (frozenset(s.tolist()),
                              {c: i for i, c in enumerate(m.tolist())}, mid_bytes(m),
                              {c: i for i, c in enumerate(m6.tolist())}, mid_bytes(m6))
    stop, midd, mb, d6, mb6 = _STOP_SETS[shared]
    size = (BUDGET_BYTES - 1 - mb - mb6 - math.ceil(len(shared) / PARTITIONS)) * 8
    k = summary[0]
    consts = ALLC[:k]
    o6 = 1 + mb
    for i in range(len(query) - 5):
        j = d6.get(int.from_bytes(query[i:i + 6], "little"))
        if j is not None and not (summary[o6 + (j >> 3)] >> (j & 7)) & 1:
            return False
    off = 1 + mb + mb6
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = midd.get(code)
        if j is not None:
            if not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
            continue
        for constant in consts:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[off + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END