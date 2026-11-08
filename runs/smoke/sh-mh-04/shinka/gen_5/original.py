# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
STOP_T = 0.9
VMAX = 16000
VMIN_FRAC = 0.04
HC = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    acc = []
    n = 0
    for i, t in enumerate(partitions):
        if i % STEP == 0:
            acc.append(np.unique(codes_of(t)))
            n += 1
    if n == 0:
        return b""
    grams, counts = np.unique(np.concatenate(acc), return_counts=True)
    frac = counts / n
    stop = np.sort(grams[frac >= STOP_T])
    cand = (frac < STOP_T) & (frac >= VMIN_FRAC)
    cg = grams[cand]
    cf = frac[cand]
    order = np.argsort(-cf, kind="stable")[:VMAX]
    tracked = np.sort(cg[order])
    hdr = np.array([len(stop), len(tracked)], dtype="<u4").tobytes()
    return hdr + stop.astype("<u4").tobytes() + tracked.astype("<u4").tobytes()


_CACHE = {}


def parse(shared):
    if shared in _CACHE:
        return _CACHE[shared]
    if len(shared) < 8:
        r = (np.zeros(0, np.uint64), np.zeros(0, np.uint64), frozenset(), {})
    else:
        ns, nt = np.frombuffer(shared[:8], dtype="<u4").tolist()
        stop = np.frombuffer(shared[8:8 + 4 * ns], dtype="<u4").astype(np.uint64)
        tr = np.frombuffer(shared[8 + 4 * ns:8 + 4 * ns + 4 * nt], dtype="<u4").astype(np.uint64)
        r = (stop, tr, frozenset(stop.tolist()), {c: i for i, c in enumerate(tr.tolist())})
    _CACHE[shared] = r
    return r


def layout(shared, nt):
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    bloom = total - nt
    bloom -= bloom % 8
    return nt, bloom, (nt + 7) // 8


def build(text: bytes, shared: bytes) -> bytes:
    stop, tr, _, _ = parse(shared)
    nt, bsize, boff = layout(shared, len(tr))
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    tbits = np.zeros(boff * 8, dtype=bool)
    if len(tr) and len(codes):
        at = np.minimum(np.searchsorted(tr, codes), len(tr) - 1)
        hit = tr[at] == codes
        tbits[at[hit]] = True
        codes = codes[~hit]
    bbits = np.zeros(bsize, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(HC)) >> np.uint64(32)) % np.uint64(bsize)
        bbits[pos.astype(np.int64)] = True
    return (np.packbits(tbits, bitorder="little").tobytes()
            + np.packbits(bbits, bitorder="little").tobytes())


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if len(query) < N:
        return True
    _, tr, sset, tdict = parse(shared)
    nt, bsize, boff = layout(shared, len(tr))
    for i in range(len(query) - N + 1):
        c = int.from_bytes(query[i:i + N], "little")
        if c in sset:
            continue
        idx = tdict.get(c)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        p = (((c * HC) % (1 << 64)) >> 32) % bsize
        if not (summary[boff + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END
