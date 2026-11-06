import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
N = 4
STOP_THRESHOLD = 0.9
DICT_LENGTHS = (6, 10, 16)
DICT_BITS = 12000          # entries in the exact presence bitmap
P1 = 60                    # partitions used to find candidates
CAND_MIN = 0.1             # candidate if df >= this in phase 1
STEP2 = 3                  # phase 2 counts every STEP2-th partition
MAX_DF = 0.995
MUL = np.uint64(0x9E3779B97F4A7C15)


def _pack(buf, off, n, w):
    c = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        c |= buf[off + j:off + j + w].astype(np.uint64) << np.uint64(8 * j)
    return c


def ghash(buf, n):
    """64-bit hash of every n-gram (n <= 8: the packed bytes themselves, salted by n)."""
    w = len(buf) - n + 1
    if w <= 0:
        return np.zeros(0, dtype=np.uint64)
    h = np.full(w, n, dtype=np.uint64)
    for off in range(0, n, 8):
        h ^= _pack(buf, off, min(8, n - off), w)
        h *= MUL
        h ^= h >> np.uint64(29)
    return h


def codes4(buf):
    w = max(len(buf) - N + 1, 0)
    return _pack(buf, 0, N, w)


def train(partitions) -> bytes:
    stop_counts = {}
    first = []
    seen4 = []
    cand = None
    df = occ = None
    n2 = 0
    for i, text in enumerate(partitions):
        buf = np.frombuffer(text, dtype=np.uint8)
        if i % 10 == 0:
            seen4.append(np.unique(codes4(buf)))
        if i < P1:
            first.append([np.unique(ghash(buf, L)) for L in DICT_LENGTHS])
            if i == P1 - 1:
                cand = []
                for li in range(len(DICT_LENGTHS)):
                    k, c = np.unique(np.concatenate([f[li] for f in first]), return_counts=True)
                    cand.append(k[c >= CAND_MIN * P1])
                first = None
                df = [np.zeros(len(c), dtype=np.int64) for c in cand]
                occ = [np.zeros(len(c), dtype=np.int64) for c in cand]
            continue
        if i % STEP2:
            continue
        n2 += 1
        for li, L in enumerate(DICT_LENGTHS):
            k, c = np.unique(ghash(buf, L), return_counts=True)
            at = np.minimum(np.searchsorted(cand[li], k), len(cand[li]) - 1)
            hit = cand[li][at] == k
            df[li][at[hit]] += 1
            occ[li][at[hit]] += c[hit]
    # stop list of 4-grams
    g, c = np.unique(np.concatenate(seen4), return_counts=True)
    stop = g[c >= math.ceil(STOP_THRESHOLD * len(seen4))].astype("<u8")
    # choose dictionary entries: weight = occurrence share within its (length, group) cell
    ents = []
    for li, L in enumerate(DICT_LENGTHS):
        f = df[li] / max(n2, 1)
        for lo, hi in ((0.01, 0.2), (0.2, MAX_DF)):
            m = (f > lo) & (f <= hi)
            tot = occ[li][m].sum()
            if tot == 0:
                continue
            w = occ[li][m] / tot
            for wk, key in zip(w, cand[li][m]):
                ents.append((wk, L, int(key)))
    ents.sort(reverse=True)
    ents = ents[:DICT_BITS]
    out = [np.array([len(stop)], dtype="<u4").tobytes(), stop.tobytes()]
    for L in DICT_LENGTHS:
        keys = np.array(sorted(k for _, l, k in ents if l == L), dtype="<u8")
        out.append(np.array([len(keys)], dtype="<u4").tobytes())
        out.append(keys.tobytes())
    return b"".join(out)


_PARSED = {}


def _parse(shared):
    p = _PARSED.get(shared)
    if p is None:
        off = 0
        ns = int(np.frombuffer(shared, dtype="<u4", count=1, offset=off)[0]); off += 4
        stop = np.frombuffer(shared, dtype="<u8", count=ns, offset=off); off += 8 * ns
        dicts = []
        base = 0
        for L in DICT_LENGTHS:
            nk = int(np.frombuffer(shared, dtype="<u4", count=1, offset=off)[0]); off += 4
            keys = np.frombuffer(shared, dtype="<u8", count=nk, offset=off); off += 8 * nk
            dicts.append((L, keys, base))
            base += nk
        size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
        lookup = {}
        for L, keys, b in dicts:
            for j, k in enumerate(keys.tolist()):
                lookup[(L, k)] = b + j
        p = _PARSED[shared] = (stop, frozenset(stop.tolist()), dicts, base, size, lookup)
    return p


def build(text: bytes, shared: bytes) -> bytes:
    stop, _, dicts, nbits, size, _ = _parse(shared)
    buf = np.frombuffer(text, dtype=np.uint8)
    bits = np.zeros(size, dtype=bool)
    for L, keys, b in dicts:
        if len(keys) == 0:
            continue
        h = np.unique(ghash(buf, L))
        at = np.minimum(np.searchsorted(keys, h), len(keys) - 1)
        hit = keys[at] == h
        bits[b + at[hit]] = True
    codes = codes4(buf)
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    bsize = size - nbits
    pos = ((codes * MUL) >> np.uint64(32)) % np.uint64(bsize)
    bits[nbits + pos.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


_QCACHE = {}


def _checks(query, shared):
    stop, stopset, dicts, nbits, size, lookup = _parse(shared)
    buf = np.frombuffer(query, dtype=np.uint8)
    pos = set()
    for L, keys, b in dicts:
        if len(buf) >= L:
            for h in ghash(buf, L).tolist():
                j = lookup.get((L, h))
                if j is not None:
                    pos.add(j)
    bsize = size - nbits
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stopset:
            continue
        pos.add(nbits + (((code * 0x9E3779B97F4A7C15) % (1 << 64)) >> 32) % bsize)
    return tuple((p >> 3, 1 << (p & 7)) for p in sorted(pos))


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    key = (query, id(shared))
    checks = _QCACHE.get(key)
    if checks is None:
        checks = _QCACHE[key] = _checks(query, shared)
    for byte, mask in checks:
        if not summary[byte] & mask:
            return False
    return True
