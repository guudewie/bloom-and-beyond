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


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    return grams[counts >= math.ceil(THRESHOLD * len(sampled))].astype("<u8").tobytes()


GC = 0x9E3779B97F4A7C15


def _gcs(codes, avail):
    u = np.unique(codes)
    n = len(u)
    if n == 0:
        return b"\x01" + (0).to_bytes(4, "little") * 2 + b"\x00"
    fb = 1 - math.exp(-n / ((avail - 1) * 8))
    h = (u * np.uint64(GC)) >> np.uint64(32)
    for r in range(24, 0, -1):
        M = n << r
        if M >= (1 << 32) or 2.0 ** -r >= fb:
            continue
        vals = np.unique((h * np.uint64(M)) >> np.uint64(32))
        c = len(vals)
        q = (vals >> np.uint64(r)).astype(np.int64)
        total = 10 + (c * r + 7) // 8 + (c + int(q[-1]) + 7) // 8
        if total > avail:
            continue
        remb = ((vals[:, None] >> np.arange(r, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(bool).ravel()
        un = np.ones(c + int(q[-1]), dtype=bool)
        un[q + np.arange(c)] = False
        return (b"\x01" + n.to_bytes(4, "little") + c.to_bytes(4, "little") + bytes([r])
                + np.packbits(remb, bitorder="little").tobytes()
                + np.packbits(un, bitorder="little").tobytes())
    return None


_DEC = {}


def _decode(summary):
    d = _DEC.get(summary)
    if d is None:
        n = int.from_bytes(summary[1:5], "little")
        c = int.from_bytes(summary[5:9], "little")
        r = summary[9]
        if c == 0:
            d = (n, r, np.zeros(0, dtype=np.uint64))
        else:
            rl = (c * r + 7) // 8
            rb = np.unpackbits(np.frombuffer(summary, dtype=np.uint8, offset=10, count=rl), bitorder="little")[:c * r]
            rem = (rb.reshape(c, r).astype(np.uint64) << np.arange(r, dtype=np.uint64)[None, :]).sum(axis=1, dtype=np.uint64)
            ub = np.unpackbits(np.frombuffer(summary, dtype=np.uint8, offset=10 + rl), bitorder="little")
            zeros = np.flatnonzero(ub == 0)[:c]
            q = (zeros - np.arange(c)).astype(np.uint64)
            d = (n, r, np.sort((q << np.uint64(r)) | rem))
        _DEC[summary] = d
    return d


def build(text: bytes, shared: bytes) -> bytes:
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - 1) * 8
    codes = codes_of(text)
    stop = np.frombuffer(shared, dtype="<u8")
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    g = _gcs(codes, size // 8 + 1)
    if g is not None:
        return g
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return b"\x00" + np.packbits(bits, bitorder="little").tobytes()


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        _STOP_SETS[shared] = frozenset(np.frombuffer(shared, dtype="<u8").tolist())
    stop = _STOP_SETS[shared]
    if len(query) < N:
        return True
    if summary[0] == 1:
        n, r, vals = _decode(summary)
        M = n << r
        for i in range(len(query) - N + 1):
            code = int.from_bytes(query[i:i + N], "little")
            if code in stop:
                continue
            if n == 0:
                return False
            v = ((((code * GC) % (1 << 64)) >> 32) * M) >> 32
            j = int(np.searchsorted(vals, v))
            if j >= len(vals) or int(vals[j]) != v:
                return False
        return True
    summary = summary[1:]
    size = len(summary) * 8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[position >> 3] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END