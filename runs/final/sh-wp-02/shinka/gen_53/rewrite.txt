# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
STOP_T = 0.92
MIDN = 22000
C = 0x9E3779B97F4A7C15
K = 2


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)) for i, t in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    thr = math.ceil(STOP_T * len(sampled))
    stop = np.sort(grams[counts >= thr])
    rest = counts < thr
    g2, c2 = grams[rest], counts[rest]
    order = np.argsort(-c2, kind="stable")[:MIDN]
    mid = np.sort(g2[order])
    return (len(stop).to_bytes(4, "little") + stop.astype("<u8").tobytes()
            + mid.astype("<u8").tobytes())


def _split(shared):
    if not shared:
        return np.zeros(0, "<u8"), np.zeros(0, "<u8")
    ns = int.from_bytes(shared[:4], "little")
    arr = np.frombuffer(shared, dtype="<u8", offset=4)
    return arr[:ns], arr[ns:]


def _sizes(shared, nmid):
    head = (nmid + 7) // 8
    return head, (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - head) * 8


def _member(arr, codes):
    if not len(arr) or not len(codes):
        return np.zeros(len(codes), bool), np.zeros(len(codes), np.int64)
    at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
    return arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, mid = _split(shared)
    head, size = _sizes(shared, len(mid))
    codes = np.unique(codes_of(text))
    hs, _ = _member(stop, codes)
    codes = codes[~hs]
    hm, at = _member(mid, codes)
    fbits = np.zeros(len(mid), dtype=bool)
    if hm.any():
        fbits[at[hm]] = True
    codes = codes[~hm]
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        h = codes * np.uint64(C)
        p1 = (h >> np.uint64(32)) % np.uint64(size)
        bits[p1.astype(np.int64)] = True
        if K > 1:
            p2 = (h & np.uint64(0xFFFFFFFF)) % np.uint64(size)
            bits[p2.astype(np.int64)] = True
    out = np.packbits(fbits, bitorder="little").tobytes()
    out = out[:head] + b"\0" * (head - len(out))
    return out + np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        stop, mid = _split(shared)
        _CACHE[shared] = (frozenset(stop.tolist()),
                          {c: i for i, c in enumerate(mid.tolist())},
                          _sizes(shared, len(mid)))
    stop, mid, (off, size) = _CACHE[shared]
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        idx = mid.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        h = (code * C) % (1 << 64)
        p = (h >> 32) % size
        if not (summary[off + (p >> 3)] >> (p & 7)) & 1:
            return False
        if K > 1:
            p = (h & 0xFFFFFFFF) % size
            if not (summary[off + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END