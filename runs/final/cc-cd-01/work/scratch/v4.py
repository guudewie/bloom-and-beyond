import math
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 20
KEEP = 150                      # sampled texts kept to recover the bytes of dictionary grams
LEVELS = (4, 5, 6, 8, 10, 12, 16)
DLO = (0.3, 0.3, 0.3, 0.25, 0.2, 0.2, 0.2)
STOP = 0.99
BLOOM_N = 4
THETA = 0.01         # bloom grams with df below this are 'rare' and get K_RARE positions
K_RARE = 2
F_BITS_PER = 8
HC = (0, 0xD6E8FEB86659FD93, 0xA0761D6478BD642F, 0xE7037ED1A0B428DB)
EDGES = (0.04, 0.12, 0.25, 0.4, 0.6, 0.75, 0.88, 0.96)
C1, C2, C3 = 0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9
M64 = (1 << 64) - 1


def keys2d(win: np.ndarray) -> np.ndarray:
    """64-bit key of every row of a (count, n) uint8 array."""
    cnt, n = win.shape
    a = np.zeros(cnt, dtype=np.uint64)
    for j in range(min(n, 8)):
        a |= win[:, j].astype(np.uint64) << np.uint64(8 * j)
    k = a * np.uint64(C1)
    if n > 8:
        b = np.zeros(cnt, dtype=np.uint64)
        for j in range(8, n):
            b |= win[:, j].astype(np.uint64) << np.uint64(8 * (j - 8))
        k ^= b * np.uint64(C2)
    k ^= np.uint64((n * C3) & M64)
    k ^= k >> np.uint64(29)
    k *= np.uint64(C2)
    k ^= k >> np.uint64(32)
    return k


def windows(data, n):
    buf = np.frombuffer(data, dtype=np.uint8)
    if len(buf) < n:
        return np.zeros((0, n), dtype=np.uint8)
    return np.lib.stride_tricks.sliding_window_view(buf, n)


def keys_of(data, n):
    return keys2d(windows(data, n))


def train(partitions) -> bytes:
    acc = {n: [] for n in LEVELS}
    kept = []
    cnt = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        cnt += 1
        for n in LEVELS:
            acc[n].append(np.unique(keys_of(text, n)))
        kept.append(text)
        if len(kept) > KEEP:
            kept.pop(0)
    stop_parts, out = [], []
    for li, n in enumerate(LEVELS):
        g, c = np.unique(np.concatenate(acc[n]), return_counts=True)
        acc[n] = None
        df = c / cnt
        stop_parts.append(g[df >= STOP])
        if n == BLOOM_N:
            freq = g[(df >= THETA) & (df < DLO[li])]
        want = g[(df >= DLO[li]) & (df < STOP)]
        found = {}
        for text in kept:
            w = windows(text, n)
            k = keys2d(w)
            hit = np.isin(k, want)
            idx = np.flatnonzero(hit)
            kk = k[idx]
            kk, first = np.unique(kk, return_index=True)
            for key, j in zip(kk.tolist(), idx[first].tolist()):
                if key not in found:
                    found[key] = w[j].tobytes()
            if len(found) == len(want):
                break
        grams = sorted(found.values())
        out.append(np.frombuffer(b"".join(grams), dtype=np.uint8).reshape(-1, n) if grams else np.zeros((0, n), np.uint8))
    stop = np.sort(np.concatenate(stop_parts)).astype("<u8")
    head = np.array([len(stop)] + [len(o) for o in out], dtype="<u4").tobytes()
    base = head + stop.tobytes() + b"".join(o.tobytes() for o in out)
    S = Shared(base + bytes(sum(len(o) for o in out)))
    el = np.zeros(S.total)
    pr = np.zeros(S.total)
    for text in kept:
        present = present_of(text, S)
        for li in range(len(LEVELS)):
            sl = slice(S.base[li], S.base[li] + S.counts[li])
            e = S.eligible(li, present)
            el[sl] += e
            pr[sl] += e & present[sl]
    p = (pr + 0.3) / (el + 0.6)
    buckets = np.searchsorted(np.array(EDGES), p).astype(np.uint8)
    fb = max(64, int(len(freq) * F_BITS_PER))
    F = np.zeros(fb, dtype=bool)
    for j in (1, 2):
        F[fpos(freq, j, fb)] = True
    return base + buckets.tobytes() + np.packbits(F, bitorder="little").tobytes()


def fpos(keys, j, size):
    return (((keys * np.uint64(HC[j])) >> np.uint64(20)) % np.uint64(size)).astype(np.int64)


def hpos(keys, j):
    """j-th bloom hash value (to be reduced mod the bloom size)."""
    return keys if j == 0 else (keys * np.uint64(HC[j])) >> np.uint64(16)


class Shared:
    def __init__(self, shared):
        L = len(LEVELS)
        head = np.frombuffer(shared[:4 * (L + 1)], dtype="<u4")
        ns = int(head[0])
        pos = 4 * (L + 1)
        self.stop = np.frombuffer(shared[pos:pos + 8 * ns], dtype="<u8")
        self.stopset = frozenset(self.stop.tolist())
        pos += 8 * ns
        self.keys = []      # per level: sorted keys
        self.order = []     # per level: argsort
        self.base = []      # per level: global index offset
        self.subs = []      # per level: list of arrays of global indices (-1 if not in dict)
        self.kmap = {}      # key -> global index
        tot = 0
        for li, n in enumerate(LEVELS):
            c = int(head[li + 1])
            grams = np.frombuffer(shared[pos:pos + c * n], dtype=np.uint8).reshape(c, n)
            pos += c * n
            k = keys2d(grams)
            o = np.argsort(k)
            self.keys.append(k[o])
            self.order.append(o)
            self.base.append(tot)
            for i, key in enumerate(k.tolist()):
                self.kmap[key] = tot + i
            subs = []
            for lj in range(li):
                m = LEVELS[lj]
                for off in range(n - m + 1):
                    sk = keys2d(np.ascontiguousarray(grams[:, off:off + m]))
                    subs.append(self.lookup(lj, sk))
            self.subs.append(subs)
            tot += c
        self.total = tot
        self.bucket = np.frombuffer(shared[pos:pos + tot], dtype=np.uint8)
        self.F = np.unpackbits(np.frombuffer(shared[pos + tot:], dtype=np.uint8), bitorder="little").astype(bool)
        self.counts = [len(k) for k in self.keys]
        self.budget = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)

    def is_rare(self, keys):
        if len(self.F) == 0:
            return np.ones(len(keys), dtype=bool)
        r = np.zeros(len(keys), dtype=bool)
        for j in (1, 2):
            r |= ~self.F[fpos(keys, j, len(self.F))]
        return r

    def lookup(self, li, k):
        """global dict index of each key at level li, -1 if absent."""
        ks = self.keys[li]
        if len(ks) == 0:
            return np.full(len(k), -1, dtype=np.int64)
        at = np.minimum(np.searchsorted(ks, k), len(ks) - 1)
        return np.where(ks[at] == k, self.order[li][at] + self.base[li], -1)

    def eligible(self, li, present):
        if li == 0:
            return np.ones(self.counts[0], dtype=bool)
        e = np.ones(self.counts[li], dtype=bool)
        for s in self.subs[li]:
            e &= (s < 0) | present[np.maximum(s, 0)]
        return e


_SH = [None, None]


def get_shared(shared):
    if _SH[0] is not shared:
        if _SH[0] is None or _SH[0] != shared:
            _SH[1] = Shared(shared)
        _SH[0] = shared
    return _SH[1]


def bits_of_int(v, width):
    return ((v >> np.arange(width)) & 1).astype(bool)


def ef_encode(posns, E):
    """Elias-Fano of sorted positions in [0,E) -> bool array; header has k (16 bits)."""
    k = len(posns)
    l = max(0, int(math.floor(math.log2(E / k)))) if k else 0
    out = [bits_of_int(k, 16), bits_of_int(l, 5)]
    if k:
        p = np.asarray(posns, dtype=np.int64)
        low = (p[:, None] >> np.arange(l)) & 1 if l else np.zeros((k, 0), np.int64)
        out.append(low.astype(bool).ravel())
        high = p >> l
        hb = np.zeros(int(high[-1]) + k, dtype=bool)
        hb[high + np.arange(k)] = True
        out.append(hb)
    return np.concatenate(out)


def present_of(text, S, want_bloom=False):
    present = np.zeros(S.total, dtype=bool)
    bloomkeys = None
    for li, n in enumerate(LEVELS):
        k = np.unique(keys_of(text, n))
        g = S.lookup(li, k)
        present[g[g >= 0]] = True
        if want_bloom and n == BLOOM_N:
            rest = k[g < 0]
            if len(S.stop):
                at = np.minimum(np.searchsorted(S.stop, rest), len(S.stop) - 1)
                rest = rest[S.stop[at] != rest]
            bloomkeys = rest
    return (present, bloomkeys) if want_bloom else present


def groups(S, li, e):
    """eligible global indices of level li, split by probability bucket."""
    idx = np.flatnonzero(e) + S.base[li]
    b = S.bucket[idx]
    return [idx[b == j] for j in range(len(EDGES) + 1)]


def encode_seq(v):
    E = len(v)
    best = np.concatenate([[False, False], v])
    for mode, sym in ((1, False), (2, True)):
        pos = np.flatnonzero(v == sym)
        ef = ef_encode(pos, E)
        if len(ef) + 2 < len(best):
            best = np.concatenate([[mode & 1 == 1, mode & 2 == 2], ef])
    return best


def build(text: bytes, shared: bytes) -> bytes:
    S = get_shared(shared)
    present, bloomkeys = present_of(text, S, True)
    parts = []
    for li in range(len(LEVELS)):
        e = S.eligible(li, present) if li else np.ones(S.counts[0], dtype=bool)
        for g in groups(S, li, e):
            if len(g):
                parts.append(encode_seq(present[g]))
    dbits = np.concatenate(parts)
    dbytes = np.packbits(dbits, bitorder="little").tobytes()
    mb = S.budget - 2 - len(dbytes)
    assert mb > 64
    nb = mb * 8
    bloom = np.zeros(nb, dtype=bool)
    rare = S.is_rare(bloomkeys)
    if K_RARE == 0:
        bloomkeys = bloomkeys[~rare]
    bloom[(bloomkeys % np.uint64(nb)).astype(np.int64)] = True
    rk = bloomkeys[rare] if K_RARE else bloomkeys[:0]
    for j in range(1, K_RARE):
        bloom[(hpos(rk, j) % np.uint64(nb)).astype(np.int64)] = True
    return mb.to_bytes(2, "little") + np.packbits(bloom, bitorder="little").tobytes() + dbytes


def decode(summary, S):
    mb = int.from_bytes(summary[:2], "little")
    bits = np.unpackbits(np.frombuffer(summary, dtype=np.uint8, offset=2 + mb), bitorder="little").astype(bool)
    present = np.zeros(S.total, dtype=bool)
    p = 0
    for li in range(len(LEVELS)):
        e = S.eligible(li, present) if li else np.ones(S.counts[0], dtype=bool)
        for idx in groups(S, li, e):
            E = len(idx)
            if not E:
                continue
            mode = int(bits[p]) + 2 * int(bits[p + 1])
            p += 2
            if mode == 0:
                present[idx] = bits[p:p + E]
                p += E
                continue
            k = int(bits[p:p + 16].dot(1 << np.arange(16)))
            l = int(bits[p + 16:p + 21].dot(1 << np.arange(5)))
            p += 21
            vals = np.full(E, mode == 1)
            if k:
                low = bits[p:p + k * l].reshape(k, l).dot(1 << np.arange(l)) if l else np.zeros(k, np.int64)
                p += k * l
                ones = np.flatnonzero(bits[p:])[:k]
                high = ones - np.arange(k)
                p += int(ones[-1]) + 1
                vals[(high << l) | low] = mode != 1
            present[idx] = vals
    absent = ~present
    return mb, int.from_bytes(np.packbits(absent, bitorder="little").tobytes(), "little")


_Q = {}
_D = {}


def plan(query, S):
    bloom = set()
    dmask = 0
    for li, n in enumerate(LEVELS):
        if len(query) < n:
            continue
        for k in keys_of(query, n).tolist():
            if k in S.stopset:
                continue
            g = S.kmap.get(k)
            if g is not None:
                dmask |= 1 << g
            elif n == BLOOM_N:
                ka = np.array([k], dtype=np.uint64)
                rare = S.is_rare(ka)[0]
                if not (rare and K_RARE == 0):
                    bloom.add(k)
                if rare:
                    for j in range(1, K_RARE):
                        bloom.add(int(hpos(ka, j)[0]))
    return tuple(bloom), dmask


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    S = get_shared(shared)
    c = _Q.get(query)
    if c is None:
        c = _Q[query] = plan(query, S)
    bloom, dmask = c
    d = _D.get(summary)
    if d is None:
        d = _D[summary] = decode(summary, S)
    mb, absent = d
    if dmask & absent:
        return False
    nb = mb * 8
    for k in bloom:
        i = k % nb
        if not summary[2 + (i >> 3)] >> (i & 7) & 1:
            return False
    return True
