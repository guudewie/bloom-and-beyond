# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.97
MID = 0.35
C = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


LONG = (5, 6)
LONG_LO = 0.40
CHUNK = 40


def ncodes(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _merge(acc, chunk, prune):
    g, c = np.unique(np.concatenate(chunk), return_counts=True)
    if prune:
        keep = c >= 2
        g, c = g[keep], c[keep]
    if acc is None:
        return g, c
    G = np.concatenate([acc[0], g])
    Cc = np.concatenate([acc[1], c])
    u, inv = np.unique(G, return_inverse=True)
    s = np.zeros(len(u), dtype=np.int64)
    np.add.at(s, inv, Cc)
    return u, s


def train(partitions) -> bytes:
    sampled = []
    longacc = {n: None for n in LONG}
    longchunk = {n: [] for n in LONG}
    count = 0
    for i, t in enumerate(partitions):
        if i % STEP:
            continue
        count += 1
        sampled.append(np.unique(codes_of(t)))
        for n in LONG:
            longchunk[n].append(np.unique(ncodes(t, n)))
        if count % CHUNK == 0:
            for n in LONG:
                longacc[n] = _merge(longacc[n], longchunk[n], True)
                longchunk[n] = []
    for n in LONG:
        if longchunk[n]:
            longacc[n] = _merge(longacc[n], longchunk[n], True)
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = math.ceil(THRESHOLD * count)
    lo = math.ceil(MID * count)
    stop = grams[counts >= hi]
    mid = grams[(counts < hi) & (counts >= lo)]
    llo = math.ceil(LONG_LO * count)
    lists = []
    for n in LONG:
        acc = longacc[n]
        if acc is None:
            lists.append(np.zeros(0, dtype=np.uint64))
        else:
            g, c = acc
            lists.append(np.sort(g[(c >= llo) & (c < hi)]))
    head = np.array([len(stop), len(mid)] + [len(l) for l in lists], dtype="<u4").tobytes()
    out = head + stop.astype("<u4").tobytes() + mid.astype("<u4").tobytes()
    for l in lists:
        out += l.astype("<u8").tobytes()
    return out


def split_shared(shared):
    if not shared:
        e = np.zeros(0, dtype=np.uint64)
        return e, e, [e for _ in LONG]
    k = 2 + len(LONG)
    head = np.frombuffer(shared[:4 * k], dtype="<u4")
    ns, nm = int(head[0]), int(head[1])
    off = 4 * k
    stop = np.frombuffer(shared[off:off + 4 * ns], dtype="<u4").astype(np.uint64)
    off += 4 * ns
    mid = np.frombuffer(shared[off:off + 4 * nm], dtype="<u4").astype(np.uint64)
    off += 4 * nm
    lists = []
    for j in range(len(LONG)):
        nl = int(head[2 + j])
        lists.append(np.frombuffer(shared[off:off + 8 * nl], dtype="<u8").astype(np.uint64))
        off += 8 * nl
    return stop, mid, lists


def _layout(shared, nmid):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    mbytes = (nmid + 7) // 8
    return mbytes, (total - mbytes) * 8


def build(text: bytes, shared: bytes) -> bytes:
    stop, mid, lists = split_shared(shared)
    nbits = len(mid) + sum(len(l) for l in lists)
    mbytes, size = _layout(shared, nbits)
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    mbits = np.zeros(mbytes * 8, dtype=bool)
    if len(mid) and len(codes):
        at = np.minimum(np.searchsorted(mid, codes), len(mid) - 1)
        hit = mid[at] == codes
        mbits[at[hit]] = True
        codes = codes[~hit]
    base = len(mid)
    for n, l in zip(LONG, lists):
        if len(l):
            lc = np.unique(ncodes(text, n))
            if len(lc):
                at = np.minimum(np.searchsorted(l, lc), len(l) - 1)
                hit = l[at] == lc
                mbits[base + at[hit]] = True
        base += len(l)
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(C)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return (np.packbits(mbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    st = _CACHE.get(shared)
    if st is None:
        s, m, lists = split_shared(shared)
        nbits = len(m) + sum(len(l) for l in lists)
        mbytes, size = _layout(shared, nbits)
        lmaps = []
        base = len(m)
        for l in lists:
            lmaps.append({c: base + i for i, c in enumerate(l.tolist())})
            base += len(l)
        st = (frozenset(s.tolist()), {c: i for i, c in enumerate(m.tolist())}, mbytes, size, lmaps)
        _CACHE[shared] = st
    stop, midmap, mbytes, size, lmaps = st
    for n, lm in zip(LONG, lmaps):
        if not lm:
            continue
        for i in range(len(query) - n + 1):
            idx = lm.get(int.from_bytes(query[i:i + n], "little"))
            if idx is not None and not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
    seen = set()
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in seen or code in stop:
            continue
        seen.add(code)
        idx = midmap.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        p = (((code * C) % (1 << 64)) >> 32) % size
        if not (summary[mbytes + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END