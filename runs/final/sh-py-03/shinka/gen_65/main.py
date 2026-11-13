# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 9423
STEP = 10
N = 4
K = 1
THRESHOLD = 0.35
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


H6 = 0x9E3779B97F4A7C15
LENS = (6, 8)
MS = (7000, 4000)
M4 = 20000


def hn_of(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return ((c * np.uint64(H6)) >> np.uint64(32)).astype(np.uint32)


def train(partitions) -> bytes:
    sampled = []
    sn = [[] for _ in LENS]
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)).astype(np.uint32))
        if i % 30 == 0:
            for t, n in enumerate(LENS):
                sn[t].append(np.unique(hn_of(text, n)))
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    order = np.argsort(-counts, kind="stable")[:M4]
    parts = [np.sort(grams[order]).astype("<u4")]
    for t in range(len(LENS)):
        tot = max(1, len(sn[t]))
        g, c = np.unique(np.concatenate(sn[t]), return_counts=True)
        ok = c <= 0.9 * tot
        g, c = g[ok], c[ok]
        order = np.argsort(-c, kind="stable")[:MS[t]]
        parts.append(np.sort(g[order]).astype("<u4"))
    head = np.array([len(p) for p in parts], dtype="<u4")
    return head.tobytes() + b"".join(p.tobytes() for p in parts)


def _parse(shared):
    k = 1 + len(LENS)
    lens = np.frombuffer(shared[:4 * k], dtype="<u4").tolist()
    out, off = [], 4 * k
    for L in lens:
        out.append(np.frombuffer(shared[off:off + 4 * L], dtype="<u4"))
        off += 4 * L
    return out


def _sizes(shared):
    d = sum(len(p) for p in _parse(shared))
    dbytes = (d + 7) // 8
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    return d, dbytes, (total - dbytes - 1) * 8


def build(text: bytes, shared: bytes) -> bytes:
    d, dbytes, size = _sizes(shared)
    codes = np.unique(codes_of(text))
    parts = _parse(shared)
    stop = parts[0].astype(np.uint64)
    dbits = np.zeros(dbytes * 8, dtype=bool)
    off = len(stop)
    for t, n in enumerate(LENS):
        g = parts[t + 1]
        if len(g):
            h = np.unique(hn_of(text, n))
            if len(h):
                at = np.minimum(np.searchsorted(g, h), len(g) - 1)
                hit = g[at] == h
                dbits[off + at[hit]] = True
        off += len(g)
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        hit = stop[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    n = max(len(codes), 1)
    k = int(min(3, max(1, round(0.693 * size / n))))
    for constant in ALLC[:k]:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


ALLC = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        parts = _parse(shared)
        stop = {c: i for i, c in enumerate(parts[0].tolist())}
        off = len(parts[0])
        dn = []
        for t, n in enumerate(LENS):
            dn.append((n, {c: off + i for i, c in enumerate(parts[t + 1].tolist())}))
            off += len(parts[t + 1])
        _STOP_SETS[shared] = (stop, dn, _sizes(shared))
    stop, dn, (d, dbytes, size) = _STOP_SETS[shared]
    consts = ALLC[:summary[0]]
    summary = summary[1:]
    for n, dd in reversed(dn):
        if not dd:
            continue
        for i in range(len(query) - n + 1):
            c = int.from_bytes(query[i:i + n], "little")
            hv = ((c * H6) % (1 << 64)) >> 32
            idx = dd.get(hv)
            if idx is not None and not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        idx = stop.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        for constant in consts:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[dbytes + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END