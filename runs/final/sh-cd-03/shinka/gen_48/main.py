# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
THRESHOLD = 0.99
ALLC = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93)
LOW = 0.25
DMAX = 27000
D5 = 3500
D6 = 2500
LOW5 = 0.25
M64 = (1 << 64) - 1


def codes_n(data, n):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _merge(g, c, ng, nc):
    ag = np.concatenate([g, ng]); ac = np.concatenate([c, nc])
    u, inv = np.unique(ag, return_inverse=True)
    s = np.zeros(len(u), dtype=np.int64)
    np.add.at(s, inv, ac)
    return u, s


def train(partitions) -> bytes:
    sampled = []
    g5 = np.zeros(0, np.uint64); c5 = np.zeros(0, np.int64)
    buf5 = []
    g6 = np.zeros(0, np.uint64); c6 = np.zeros(0, np.int64)
    buf6 = []
    ns = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        ns += 1
        sampled.append(np.unique(codes_n(text, 4)))
        buf5.append(np.unique(codes_n(text, 5)))
        buf6.append(np.unique(codes_n(text, 6)))
        if len(buf6) >= 50:
            u, cc = np.unique(np.concatenate(buf6), return_counts=True)
            keep = cc >= 3
            g6, c6 = _merge(g6, c6, u[keep], cc[keep].astype(np.int64))
            buf6 = []
        if len(buf5) >= 50:
            u, cc = np.unique(np.concatenate(buf5), return_counts=True)
            keep = cc >= 3
            g5, c5 = _merge(g5, c5, u[keep], cc[keep].astype(np.int64))
            buf5 = []
    if buf5:
        u, cc = np.unique(np.concatenate(buf5), return_counts=True)
        keep = cc >= 2
        g5, c5 = _merge(g5, c5, u[keep], cc[keep].astype(np.int64))
    if buf6:
        u, cc = np.unique(np.concatenate(buf6), return_counts=True)
        keep = cc >= 2
        g6, c6 = _merge(g6, c6, u[keep], cc[keep].astype(np.int64))
    if ns == 0:
        return b""
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    hi = math.ceil(THRESHOLD * ns)
    stop = np.sort(grams[counts >= hi])
    mid = (counts < hi) & (counts >= math.ceil(LOW * ns))
    mg, mc = grams[mid], counts[mid]
    if len(mg) > DMAX:
        mg = mg[np.argsort(-mc, kind="stable")[:DMAX]]
    dic = np.sort(mg)
    m5 = (c5 < hi) & (c5 >= math.ceil(LOW5 * ns))
    fg, fc = g5[m5], c5[m5]
    order = np.argsort(np.abs(fc - 0.5 * ns), kind="stable")[:D5]
    m6 = (c6 < hi) & (c6 >= math.ceil(LOW5 * ns))
    hg, hc = g6[m6], c6[m6]
    o6 = np.argsort(np.abs(hc - 0.5 * ns), kind="stable")[:D6]
    d5 = np.unique(np.concatenate([fg[order], hg[o6]]))
    return (np.array([len(stop), len(dic), len(d5)], dtype="<u4").tobytes()
            + stop.astype("<u4").tobytes() + dic.astype("<u4").tobytes()
            + d5.astype("<u8").tobytes())


class Layout:
    def __init__(self, shared):
        e = np.zeros(0, dtype=np.uint64)
        s = d = f = e
        if shared:
            a, b, c = np.frombuffer(shared[:12], dtype="<u4").tolist()
            o = 12
            s = np.frombuffer(shared[o:o + 4 * a], dtype="<u4").astype(np.uint64); o += 4 * a
            d = np.frombuffer(shared[o:o + 4 * b], dtype="<u4").astype(np.uint64); o += 4 * b
            f = np.frombuffer(shared[o:o + 8 * c], dtype="<u8").astype(np.uint64)
        self.stop, self.dic, self.d5 = s, d, f
        self.total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
        self.dbytes = (len(d) + 7) // 8
        self.fbytes = (len(f) + 7) // 8
        self.boff = 1 + self.dbytes + self.fbytes
        self.size = (self.total - self.boff) * 8
        self._q = None

    def qmaps(self):
        if self._q is None:
            self._q = (frozenset(self.stop.tolist()),
                       {g: i for i, g in enumerate(self.dic.tolist())},
                       {g: i for i, g in enumerate(self.d5.tolist())})
        return self._q


_LAYOUTS = {}


def _layout(shared):
    L = _LAYOUTS.get(shared)
    if L is None:
        L = _LAYOUTS[shared] = Layout(shared)
    return L


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0:
        return np.zeros(len(codes), dtype=bool), None
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    L = _layout(shared)
    codes = np.unique(codes_n(text, 4))
    m, _ = _member(L.stop, codes)
    codes = codes[~m]
    dbits = np.zeros(L.dbytes * 8, dtype=bool)
    m, at = _member(L.dic, codes)
    if at is not None:
        dbits[at[m].astype(np.int64)] = True
    codes = codes[~m]
    fbits = np.zeros(L.fbytes * 8, dtype=bool)
    m5, at5 = _member(L.d5, np.unique(np.concatenate([codes_n(text, 5), codes_n(text, 6)])))
    if at5 is not None:
        fbits[at5[m5].astype(np.int64)] = True
    size = L.size
    bits = np.zeros(size, dtype=bool)
    n = max(len(codes), 1)
    k = int(max(1, min(4, round(0.693 * size / n))))
    for c in ALLC[:k]:
        pos = ((codes * np.uint64(c)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(fbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_PLANS = {}


def _plan(L, query):
    stop, dic, d5 = L.qmaps()
    fixed = []
    hashed = []
    for n in (5, 6):
        for i in range(len(query) - n + 1):
            j = d5.get(int.from_bytes(query[i:i + n], "little"))
            if j is not None:
                j += L.dbytes * 8
                fixed.append((1 + (j >> 3), 1 << (j & 7)))
    for i in range(len(query) - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        j = dic.get(code)
        if j is not None:
            fixed.append((1 + (j >> 3), 1 << (j & 7)))
            continue
        hp = []
        for c in ALLC:
            p = (((code * c) & M64) >> 32) % L.size
            hp.append((L.boff + (p >> 3), 1 << (p & 7)))
        hashed.append(hp)
    return tuple(set(fixed)), tuple(tuple(h) for h in hashed)


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    key = (shared, query)
    pl = _PLANS.get(key)
    if pl is None:
        if len(_PLANS) > 5000:
            _PLANS.clear()
        pl = _PLANS[key] = _plan(_layout(shared), query)
    fixed, hashed = pl
    for b, msk in fixed:
        if not summary[b] & msk:
            return False
    if hashed:
        k = summary[0]
        for hp in hashed:
            for b, msk in hp[:k]:
                if not summary[b] & msk:
                    return False
    return True
# EVOLVE-BLOCK-END