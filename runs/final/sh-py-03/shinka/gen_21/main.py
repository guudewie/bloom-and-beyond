# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 9423
STEP = 10
N = 4
K = 1
THRESHOLD = 0.99
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def codes8_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - 7, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(8):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


STEP8 = 30
MAX8 = 6000


def train(partitions) -> bytes:
    sampled = []
    s8 = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)))
        if i % STEP8 == 0:
            s8.append(np.unique(codes8_of(text)))
    g8, c8 = np.unique(np.concatenate(s8), return_counts=True)
    n8 = len(s8)
    m8 = (c8 >= math.ceil(0.15 * n8)) & (c8 <= int(0.9 * n8))
    g8, c8 = g8[m8], c8[m8]
    if len(g8) > MAX8:
        g8 = g8[np.argsort(-c8, kind="stable")[:MAX8]]
    g8 = np.sort(g8)
    del s8
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    stop = grams[counts >= math.ceil(THRESHOLD * len(sampled))]
    mid = (counts < math.ceil(THRESHOLD * len(sampled))) & (counts >= math.ceil(0.2 * len(sampled)))
    mg, mc = grams[mid], counts[mid]
    if len(mg) > MAXDICT:
        mg = mg[np.argsort(-mc, kind="stable")[:MAXDICT]]
    mg = np.sort(mg)
    head = np.array([len(stop), len(mg), len(g8)], dtype="<u4").tobytes()
    return head + stop.astype("<u4").tobytes() + mg.astype("<u4").tobytes() + g8.astype("<u8").tobytes()


MAXDICT = 22000


def _parse(shared):
    if not shared:
        return np.zeros(0, np.uint64), np.zeros(0, np.uint64), np.zeros(0, np.uint64)
    ns, nd, n8 = (int(x) for x in np.frombuffer(shared[:12], dtype="<u4"))
    arr = np.frombuffer(shared[12:12 + 4 * (ns + nd)], dtype="<u4").astype(np.uint64)
    a8 = np.frombuffer(shared[12 + 4 * (ns + nd):], dtype="<u8").astype(np.uint64)
    return arr[:ns], arr[ns:], a8


def build(text: bytes, shared: bytes) -> bytes:
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    codes = np.unique(codes_of(text))
    stop, dic, d8 = _parse(shared)
    n8 = len(d8)
    bits = np.zeros(size, dtype=bool)
    if n8:
        c8 = np.unique(codes8_of(text))
        at = np.minimum(np.searchsorted(d8, c8), n8 - 1)
        hit = d8[at] == c8
        bits[size - n8 + at[hit].astype(np.int64)] = True
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    nd = len(dic)
    if nd:
        at = np.minimum(np.searchsorted(dic, codes), nd - 1)
        hit = dic[at] == codes
        bits[at[hit].astype(np.int64)] = True
        codes = codes[~hit]
    size -= nd + n8
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[nd + positions.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        s, d, e = _parse(shared)
        _STOP_SETS[shared] = (frozenset(s.tolist()), {c: i for i, c in enumerate(d.tolist())},
                              {c: i for i, c in enumerate(e.tolist())})
    stop, dic, d8 = _STOP_SETS[shared]
    nd = len(dic)
    n8 = len(d8)
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    size = total - nd - n8
    base8 = total - n8
    if n8:
        for i in range(len(query) - 7):
            j = d8.get(int.from_bytes(query[i:i + 8], "little"))
            if j is not None:
                p = base8 + j
                if not (summary[p >> 3] >> (p & 7)) & 1:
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
            position = nd + (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[position >> 3] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END