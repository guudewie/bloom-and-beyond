import math
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
N = 4
STEP = 5
T = 0.2
NBINS = 16
C1 = 0x9E3779B97F4A7C15
M64 = (1 << 64) - 1


def codes_of(data):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - N + 1, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(N):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return c


def train(partitions):
    acc = []
    n = 0
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            acc.append(np.unique(codes_of(text)).astype(np.uint32))
            n += 1
    g, c = np.unique(np.concatenate(acc), return_counts=True)
    keep = c >= T * n
    g, c = g[keep], c[keep]
    order = np.argsort(-c, kind='stable')
    g, c = g[order], c[order]
    p = np.minimum(np.round(c / n * 255), 255).astype(np.uint8)
    return np.uint32(len(g)).tobytes() + g.astype('<u4').tobytes() + p.tobytes()


_SH = {}


def parse_shared(shared):
    r = _SH.get(shared)
    if r is None:
        n = int(np.frombuffer(shared[:4], '<u4')[0])
        g = np.frombuffer(shared[4:4 + 4 * n], '<u4')
        p = np.frombuffer(shared[4 + 4 * n:4 + 5 * n], np.uint8).astype(np.float64) / 255
        # bins: contiguous ranges in df-desc order
        edges = np.linspace(0, n, NBINS + 1).astype(np.int64)
        bins = []
        for b in range(NBINS):
            lo, hi = edges[b], edges[b + 1]
            bins.append((int(lo), int(hi), bool(p[lo:hi].mean() >= 0.5) if hi > lo else True))
        sorter = np.argsort(g)
        gl = g.tolist()
        r = (n, g, p, bins, sorter, {v: i for i, v in enumerate(gl)})
        _SH[shared] = r
    return r


# ---- Elias-Fano for sorted ints in [0,u)
class BW:
    def __init__(self):
        self.parts = []

    def add(self, bits):
        self.parts.append(np.asarray(bits, dtype=np.uint8))

    def addint(self, v, w):
        if w:
            self.add((np.uint64(v) >> np.arange(w, dtype=np.uint64)) & np.uint64(1))

    def bits(self):
        return np.concatenate(self.parts) if self.parts else np.zeros(0, np.uint8)


def ef_encode(bw, vals, u):
    n = len(vals)
    bw.addint(n, 16)
    if n == 0:
        return
    l = max(0, int(math.floor(math.log2(u / n)))) if u > n else 0
    vals = np.asarray(vals, dtype=np.int64)
    if l:
        low = ((vals[:, None] >> np.arange(l)) & 1).astype(np.uint8).ravel()
        bw.add(low)
    high = vals >> l
    hb = np.zeros(int(high[-1]) + n + 1, np.uint8)
    hb[high + np.arange(n)] = 1
    bw.add(hb[:int(high[-1]) + n])  # last one included, no terminator needed


def ef_decode(bits, pos, u):
    n = int((bits[pos:pos + 16].astype(np.int64) << np.arange(16)).sum()); pos += 16
    if n == 0:
        return np.zeros(0, np.int64), pos
    l = max(0, int(math.floor(math.log2(u / n)))) if u > n else 0
    if l:
        low = bits[pos:pos + n * l].reshape(n, l).astype(np.int64)
        low = (low << np.arange(l)).sum(1)
        pos += n * l
    else:
        low = 0
    # high: find n ones
    ones = np.flatnonzero(bits[pos:])[:n]
    high = ones - np.arange(n)
    pos += int(ones[-1]) + 1
    return (high << l) | low, pos


def build(text, shared):
    budget = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    n, g, p, bins, sorter, _ = parse_shared(shared)
    codes = np.unique(codes_of(text))
    gs = g[sorter]
    at = np.minimum(np.searchsorted(gs, codes), n - 1)
    inV = gs[at] == codes
    present = np.zeros(n, bool)
    present[sorter[at[inV]]] = True
    rest = codes[~inV]
    bw = BW()
    for lo, hi, maj in bins:
        seg = present[lo:hi]
        exc = np.flatnonzero(~seg if maj else seg)
        ef_encode(bw, exc, hi - lo)
    eb = bw.bits()
    nb = len(eb)
    nbytes = (nb + 7) // 8
    size = max(budget - nbytes * 8 - 32, 8)
    bits = np.zeros(size, bool)
    pos = ((rest * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
    bits[pos.astype(np.int64)] = True
    head = np.uint32(nbytes).tobytes()
    return head + np.packbits(eb, bitorder='little').tobytes() + np.packbits(bits, bitorder='little').tobytes()


_SUM = {}
_Q = {}


def decode(summary, shared):
    n, g, p, bins, sorter, _ = parse_shared(shared)
    nbytes = int.from_bytes(summary[:4], 'little')
    bits = np.unpackbits(np.frombuffer(summary, np.uint8, nbytes, 4), bitorder='little')
    present = np.zeros(n, bool)
    pos = 0
    for lo, hi, maj in bins:
        exc, pos = ef_decode(bits, pos, hi - lo)
        if maj:
            present[lo:hi] = True
            present[lo + exc] = False
        else:
            present[lo + exc] = True
    vb = np.packbits(present, bitorder='little').tobytes()
    bloom = summary[4 + nbytes:]
    size = len(bloom) * 8
    return vb, bloom, size


def may_contain(summary, query, shared):
    key = (query, shared)
    qi = _Q.get(key)
    if qi is None:
        vmap = parse_shared(shared)[5]
        vi, hs = [], []
        for i in range(len(query) - N + 1):
            code = int.from_bytes(query[i:i + N], 'little')
            j = vmap.get(code)
            if j is not None:
                vi.append(j)
            else:
                hs.append(((code * C1) & M64) >> 32)
        qi = (vi, hs)
        _Q[key] = qi
    d = _SUM.get(summary)
    if d is None:
        d = decode(summary, shared)
        _SUM[summary] = d
    vb, bloom, size = d
    for j in qi[0]:
        if not (vb[j >> 3] >> (j & 7)) & 1:
            return False
    for h in qi[1]:
        x = h % size
        if not (bloom[x >> 3] >> (x & 7)) & 1:
            return False
    return True
