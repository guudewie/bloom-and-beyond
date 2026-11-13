# EVOLVE-BLOCK-START
import math
import struct

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
STOP_FRAC = 0.99
M = 20000
MUL = 0x9E3779B97F4A7C15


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
    thr = math.ceil(STOP_FRAC * len(sampled))
    stop = np.sort(grams[counts >= thr])
    rest = counts < thr
    g2, c2 = grams[rest], counts[rest]
    order = np.argsort(-c2, kind="stable")[:M]
    exact = np.sort(g2[order])
    return (struct.pack("<II", len(stop), len(exact)) + stop.astype("<u4").tobytes()
            + exact.astype("<u4").tobytes())


def _parse(shared):
    ns, ne = struct.unpack_from("<II", shared, 0)
    stop = np.frombuffer(shared, dtype="<u4", count=ns, offset=8).astype(np.uint64)
    exact = np.frombuffer(shared, dtype="<u4", count=ne, offset=8 + 4 * ns).astype(np.uint64)
    return stop, exact


def _sizes(shared, ne):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    eb = (ne + 7) // 8
    return eb, (total - eb) * 8


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, exact = _parse(shared)
    eb, bsize = _sizes(shared, len(exact))
    codes = np.unique(codes_of(text))
    ins, _ = _member(stop, codes)
    codes = codes[~ins]
    ine, at = _member(exact, codes)
    ebits = np.zeros(eb * 8, dtype=bool)
    ebits[at[ine]] = True
    rest = codes[~ine]
    bbits = np.zeros(bsize, dtype=bool)
    pos = ((rest * np.uint64(MUL)) >> np.uint64(32)) % np.uint64(bsize)
    bbits[pos.astype(np.int64)] = True
    return (np.packbits(ebits, bitorder="little").tobytes()
            + np.packbits(bbits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, exact = _parse(shared)
        eb, bsize = _sizes(shared, len(exact))
        c = (frozenset(stop.tolist()), {g: i for i, g in enumerate(exact.tolist())}, eb, bsize)
        _CACHE[shared] = c
    stop, idx, eb, bsize = c
    M64 = (1 << 64) - 1
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = idx.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
        else:
            p = (((code * MUL) & M64) >> 32) % bsize
            if not (summary[eb + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END
