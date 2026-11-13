# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 6926
STEP = 10
N = 4
K = 1
THRESHOLD = 0.9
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


def _encode(pos, m, k):
    n = len(pos)
    gaps = np.diff(np.concatenate([np.zeros(1, np.int64), pos]))
    q = gaps >> k
    r = gaps & ((1 << k) - 1)
    U = int(n + q.sum())
    ub = np.ones(U, dtype=np.uint8)
    zero_at = np.cumsum(q + 1) - 1
    ub[zero_at] = 0
    ubytes = np.packbits(ub, bitorder="little").tobytes()
    if k > 0:
        rb = ((r[:, None] >> np.arange(k)) & 1).astype(np.uint8).ravel()
        rbytes = np.packbits(rb, bitorder="little").tobytes()
    else:
        rbytes = b""
    head = int(m).to_bytes(4, "little") + bytes([k]) + int(n).to_bytes(4, "little") + len(ubytes).to_bytes(4, "little")
    return head + ubytes + rbytes


def build(text: bytes, shared: bytes) -> bytes:
    budget = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    codes = codes_of(text)
    stop = np.frombuffer(shared, dtype="<u8")
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    codes = np.unique(codes)
    hashed = (codes * np.uint64(CONSTANTS[0])) >> np.uint64(32)
    ne = max(len(codes), 1)
    m = max(int(ne * 6), 64)
    while True:
        pos = np.unique((hashed % np.uint64(m)).astype(np.int64))
        n = max(len(pos), 1)
        k0 = max(0, int(math.log2(max(m / n, 1.0) * 0.69)))
        best = None
        for k in (max(k0 - 1, 0), k0, k0 + 1):
            enc = _encode(pos, m, k)
            if best is None or len(enc) < len(best):
                best = enc
        if len(best) <= budget or m <= 64:
            if len(best) <= budget:
                return best
            # fallback: tiny m, all bits set
            m = 8
            return _encode(np.arange(m, dtype=np.int64), m, 0)
        m = int(m * 0.96)


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process
_DEC = {}


def _decode(summary):
    m = int.from_bytes(summary[0:4], "little")
    k = summary[4]
    n = int.from_bytes(summary[5:9], "little")
    ul = int.from_bytes(summary[9:13], "little")
    ub = np.unpackbits(np.frombuffer(summary[13:13 + ul], dtype=np.uint8), bitorder="little")
    z = np.flatnonzero(ub == 0)[:n].astype(np.int64)
    q = np.diff(np.concatenate([np.array([-1], np.int64), z])) - 1
    if k > 0:
        rb = np.unpackbits(np.frombuffer(summary[13 + ul:], dtype=np.uint8), bitorder="little")[:n * k]
        r = (rb.reshape(n, k).astype(np.int64) << np.arange(k)).sum(axis=1)
    else:
        r = np.zeros(n, np.int64)
    pos = np.cumsum((q << k) | r)
    bits = np.zeros(m, dtype=bool)
    bits[pos] = True
    return m, np.packbits(bits, bitorder="little").tobytes()


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        _STOP_SETS[shared] = frozenset(np.frombuffer(shared, dtype="<u8").tolist())
    stop = _STOP_SETS[shared]
    d = _DEC.get(summary)
    if d is None:
        d = _decode(summary)
        _DEC[summary] = d
    size, bm = d
    constant = CONSTANTS[0]
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        position = (((code * constant) % (1 << 64)) >> 32) % size
        if not (bm[position >> 3] >> (position & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END