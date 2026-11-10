import math
import numpy as np

PARTITIONS = 9423
BUDGET = 6250
LS = (4, 5, 6, 8)        # gram lengths considered
BLOOM_NS = (4,)          # lengths inserted into the Bloom filter when not in dictionary
LO = 0.3                # dictionary: df in [LO, HI)
HI = 0.995               # stop: df >= HI
DMAX = 20000
SAMPLE = 4
M1 = 0x9E3779B97F4A7C15
M2 = 0xC2B2AE3D27D4EB4F
MASK = (1 << 64) - 1
U = np.uint64


def _codes(arr, n):
    w = len(arr) - n + 1
    if w <= 0:
        return np.zeros(0, np.uint64)
    c = np.zeros(w, np.uint64)
    a = arr.astype(np.uint64)
    for j in range(n):
        c |= a[j:j + w] << U(8 * j)
    return c


def _h32(arr, n):
    with np.errstate(over='ignore'):
        if n <= 8:
            c = _codes(arr, n)
            return ((c * U(M1) + U(n * M2 & MASK)) >> U(32)).astype(np.uint32)
        c1 = _codes(arr[:len(arr) - (n - 8)], 8)
        c2 = _codes(arr[8:], n - 8)
        return ((((c1 * U(M1)) ^ (c2 * U(M2))) + U(n)) * U(M1) >> U(32)).astype(np.uint32)


def _qh32(q, n):
    out = []
    for i in range(len(q) - n + 1):
        if n <= 8:
            c = int.from_bytes(q[i:i + n], 'little')
            out.append(((c * M1 + (n * M2 & MASK)) & MASK) >> 32)
        else:
            c1 = int.from_bytes(q[i:i + 8], 'little'); c2 = int.from_bytes(q[i + 8:i + n], 'little')
            out.append(((((((c1 * M1) & MASK) ^ ((c2 * M2) & MASK)) + n) & MASK) * M1 & MASK) >> 32)
    return out


def train(partitions) -> bytes:
    counts = {n: None for n in LS}
    buf = {n: [] for n in LS}
    total = 0

    def flush():
        for n in LS:
            if not buf[n]:
                continue
            u, c = np.unique(np.concatenate(buf[n]), return_counts=True)
            if counts[n] is not None:
                u = np.concatenate([counts[n][0], u]); c = np.concatenate([counts[n][1], c])
                o = np.argsort(u, kind='stable'); u = u[o]; c = c[o]
                first = np.r_[True, u[1:] != u[:-1]]
                idx = np.cumsum(first) - 1
                c = np.bincount(idx, weights=c).astype(np.int32); u = u[first]
            counts[n] = (u, c.astype(np.int32)); buf[n] = []

    for i, text in enumerate(partitions):
        if i % SAMPLE:
            continue
        arr = np.frombuffer(text, np.uint8)
        for n in LS:
            buf[n].append(np.unique(_h32(arr, n)))
        total += 1
        if total % 200 == 0:
            flush()
    flush()
    return make_shared({n: (counts[n][0], counts[n][1] / total) for n in LS})


def make_shared(stats):
    stop, dic, dicdf = [], [], []
    for n in LS:
        u, f = stats[n]
        stop.append(u[f >= HI])
        m = (f >= LO) & (f < HI)
        dic.append(u[m]); dicdf.append(f[m])
    dic = np.concatenate(dic); dicdf = np.concatenate(dicdf)
    if len(dic) > DMAX:
        o = np.argsort(np.abs(dicdf - 0.5))[:DMAX]  # prefer df near 0.5
        dic = dic[o]
    dic = np.unique(dic)
    stop = np.setdiff1d(np.unique(np.concatenate(stop)), dic)
    return np.array([len(dic)], '<u4').tobytes() + dic.astype('<u4').tobytes() + stop.astype('<u4').tobytes()


def _parse(shared):
    nd = int(np.frombuffer(shared[:4], '<u4')[0])
    dic = np.frombuffer(shared[4:4 + 4 * nd], '<u4')
    stop = np.frombuffer(shared[4 + 4 * nd:], '<u4')
    return dic, stop


def build(text: bytes, shared: bytes) -> bytes:
    budget = BUDGET - math.ceil(len(shared) / PARTITIONS)
    dic, stop = _parse(shared)
    nd = len(dic)
    nbloom = budget * 8 - nd
    arr = np.frombuffer(text, np.uint8)
    bits = np.zeros(budget * 8, bool)
    for n in LS:
        h = np.unique(_h32(arr, n))
        if len(dic):
            at = np.minimum(np.searchsorted(dic, h), nd - 1)
            ind = dic[at] == h
            bits[at[ind]] = True
            h = h[~ind]
        if n in BLOOM_NS:
            if len(stop):
                at = np.minimum(np.searchsorted(stop, h), len(stop) - 1)
                h = h[stop[at] != h]
            pos = nd + (h.astype(np.uint64) * U(nbloom) >> U(32)).astype(np.int64)
            bits[pos] = True
    return np.packbits(bits, bitorder='little').tobytes()


_SH = {}
_QC = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    checks = _QC.get(query)
    if checks is None:
        if shared not in _SH:
            dic, stop = _parse(shared)
            _SH.clear()
            _QC.clear()
            _SH[shared] = ({int(h): i for i, h in enumerate(dic.tolist())}, frozenset(stop.tolist()))
        dicmap, stop = _SH[shared]
        budget = BUDGET - math.ceil(len(shared) / PARTITIONS)
        nd = len(dicmap)
        nbloom = budget * 8 - nd
        cs = set()
        for n in LS:
            for h in _qh32(query, n):
                if h in dicmap:
                    p = dicmap[h]
                elif n in BLOOM_NS and h not in stop:
                    p = nd + ((h * nbloom) >> 32)
                else:
                    continue
                cs.add((p >> 3, 1 << (p & 7)))
        checks = tuple(cs)
        if len(_QC) > 100000:
            _QC.clear()
        _QC[query] = checks
    for i, m in checks:
        if not summary[i] & m:
            return False
    return True
