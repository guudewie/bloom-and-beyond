# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
M_FREQ = 4096
C4 = 0x9E3779B97F4A7C15
C8 = 0xC2B2AE3D27D4EB4F
CA = 0xD6E8FEB86659FD93
AMASK = 7
M64 = (1 << 64) - 1


def codes_n(buf, n):
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def codes_of(data: bytes) -> np.ndarray:
    return codes_n(np.frombuffer(data, dtype=np.uint8), N)


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    is_stop = counts >= math.ceil(THRESHOLD * len(sampled))
    stop = grams[is_stop]
    rest, rc = grams[~is_stop], counts[~is_stop]
    order = np.argsort(-rc, kind="stable")[:M_FREQ]
    freq = np.sort(rest[order])
    head = np.array([len(stop), len(freq)], dtype="<u4").tobytes()
    return head + stop.astype("<u8").tobytes() + freq.astype("<u8").tobytes()


def parse(shared: bytes):
    if len(shared) < 8:
        return np.zeros(0, dtype="<u8"), np.zeros(0, dtype="<u8")
    ns, nf = np.frombuffer(shared[:8], dtype="<u4")
    ns, nf = int(ns), int(nf)
    stop = np.frombuffer(shared[8:8 + 8 * ns], dtype="<u8")
    freq = np.frombuffer(shared[8 + 8 * ns:8 + 8 * (ns + nf)], dtype="<u8")
    return stop, freq


def build(text: bytes, shared: bytes) -> bytes:
    stop, freq = parse(shared)
    fb = (len(freq) + 7) // 8
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - fb) * 8
    buf = np.frombuffer(text, dtype=np.uint8)
    c4all = codes_n(buf, 4)
    c8all = codes_n(buf, 8)
    anchor = (((c4all * np.uint64(CA)) >> np.uint64(32)) & np.uint64(AMASK)) == 0
    anchor = anchor[:len(c8all)]
    c8 = np.unique(c8all[anchor])
    codes = np.unique(c4all)
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    fbits = np.zeros(fb * 8, dtype=bool)
    if len(freq) and len(codes):
        at = np.minimum(np.searchsorted(freq, codes), len(freq) - 1)
        hit = freq[at] == codes
        fbits[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    p = ((codes * np.uint64(C4)) >> np.uint64(32)) % np.uint64(size)
    bits[p.astype(np.int64)] = True
    p = ((c8 * np.uint64(C8)) >> np.uint64(32)) % np.uint64(size)
    bits[p.astype(np.int64)] = True
    return (np.packbits(fbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        s, f = parse(shared)
        _CACHE[shared] = (frozenset(s.tolist()),
                          {c: i for i, c in enumerate(f.tolist())},
                          (len(f) + 7) // 8)
    stop, fidx, fb = _CACHE[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - fb) * 8
    L = len(query)
    for i in range(L - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if i + 8 <= L and (((code * CA) & M64) >> 32) & AMASK == 0:
            c8 = int.from_bytes(query[i:i + 8], "little")
            pos = (((c8 * C8) & M64) >> 32) % size
            if not (summary[fb + (pos >> 3)] >> (pos & 7)) & 1:
                return False
        if code in stop:
            continue
        j = fidx.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        pos = (((code * C4) & M64) >> 32) % size
        if not (summary[fb + (pos >> 3)] >> (pos & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END