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


DICT_LOW = 0.25
DICT_MAX = 16000


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    del sampled
    m = len(grams) and 1
    total = max(1, len(grams) and int(counts.max()))
    ns = max(1, math.ceil(THRESHOLD * (len(counts) and 0) ) )
    # number of sampled partitions
    return _pack(grams, counts)


def _pack(grams, counts):
    nsamp = int(_pack.nsamp) if hasattr(_pack, "nsamp") else 0
    return b""


def train(partitions) -> bytes:  # noqa: F811
    nsamp = 0
    sampled = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)).astype(np.uint32))
            nsamp += 1
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    del sampled
    stop_mask = counts >= math.ceil(THRESHOLD * nsamp)
    stop = np.sort(grams[stop_mask]).astype("<u4")
    dmask = (~stop_mask) & (counts >= math.ceil(DICT_LOW * nsamp))
    dg, dc = grams[dmask], counts[dmask]
    if len(dg) > DICT_MAX:
        dg = dg[np.argsort(-dc, kind="stable")[:DICT_MAX]]
    dg = np.sort(dg).astype("<u4")
    return (np.array([len(stop), len(dg)], dtype="<u4").tobytes()
            + stop.tobytes() + dg.tobytes())


def _parse(shared):
    if len(shared) < 8:
        return np.zeros(0, np.uint64), np.zeros(0, np.uint64)
    ns, nd = np.frombuffer(shared[:8], dtype="<u4").tolist()
    stop = np.frombuffer(shared, dtype="<u4", count=ns, offset=8).astype(np.uint64)
    dg = np.frombuffer(shared, dtype="<u4", count=nd, offset=8 + 4 * ns).astype(np.uint64)
    return stop, dg


def _sizes(shared, nd):
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS))
    dbytes = (nd + 7) // 8
    return dbytes, (total - dbytes) * 8


def build(text: bytes, shared: bytes) -> bytes:
    stop, dg = _parse(shared)
    dbytes, size = _sizes(shared, len(dg))
    codes = np.unique(codes_of(text))
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    dbits = np.zeros(dbytes * 8, dtype=bool)
    if len(dg) and len(codes):
        at = np.minimum(np.searchsorted(dg, codes), len(dg) - 1)
        hit = dg[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        stop, dg = _parse(shared)
        _CACHE[shared] = (frozenset(stop.tolist()),
                          {c: i for i, c in enumerate(dg.tolist())}, len(dg))
    stop, dmap, nd = _CACHE[shared]
    dbytes, size = _sizes(shared, nd)
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = dmap.get(code)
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