import math
import numpy as np

PARTITIONS = 9423
BUDGET = 6250
LS = (4, 5, 6, 8)          # gram lengths considered
BLOOM_HI = {4: 0.995, 5: 0.0, 6: 0.0, 8: 0.0}   # length -> grams with df below go to bloom (0 = never)
DICT_LO = {4: 0.3, 5: 0.3, 6: 0.3, 8: 0.3}    # dict candidates df >= this
HI = 0.995
DMAX = 20000
KMAX = 4
SAMPLE = 4
M1 = 0x9E3779B97F4A7C15
M2 = 0xC2B2AE3D27D4EB4F
M3 = 0xD6E8FEB86659FD93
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
        c = _codes(arr, n)
        return ((c * U(M1) + U(n * M2 & MASK)) >> U(32)).astype(np.uint32)


def _qh32(q, n):
    out = []
    for i in range(len(q) - n + 1):
        c = int.from_bytes(q[i:i + n], 'little')
        out.append(((c * M1 + (n * M2 & MASK)) & MASK) >> 32)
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
        if BLOOM_HI[n] > 0:
            stop.append(u[f >= BLOOM_HI[n]])
        m = (f >= DICT_LO[n]) & (f < HI)
        dic.append(u[m]); dicdf.append(f[m])
    dic = np.concatenate(dic); dicdf = np.concatenate(dicdf)
    if len(dic) > DMAX:
        o = np.argsort(np.abs(dicdf - 0.5), kind='stable')[:DMAX]
        dic = dic[o]
    dic = np.unique(dic)
    stop = np.setdiff1d(np.unique(np.concatenate(stop)), dic)
    return np.array([len(dic)], '<u4').tobytes() + dic.astype('<u4').tobytes() + stop.astype('<u4').tobytes()


def _parse(shared):
    nd = int(np.frombuffer(shared[:4], '<u4')[0])
    dic = np.frombuffer(shared[4:4 + 4 * nd], '<u4')
    stop = np.frombuffer(shared[4 + 4 * nd:], '<u4')
    return dic, stop


def _isin_sorted(sorted_arr, h):
    if not len(sorted_arr):
        return np.zeros(len(h), bool), None
    at = np.minimum(np.searchsorted(sorted_arr, h), len(sorted_arr) - 1)
    return sorted_arr[at] == h, at


def build(text: bytes, shared: bytes) -> bytes:
    budget = BUDGET - math.ceil(len(shared) / PARTITIONS)
    dic, stop = _parse(shared)
    nd = len(dic)
    nbloom = budget * 8 - 8 - nd
    arr = np.frombuffer(text, np.uint8)
    dbits = np.zeros(nd, bool)
    elems = []
    for n in LS:
        h = np.unique(_h32(arr, n))
        ind, at = _isin_sorted(dic, h)
        if at is not None:
            dbits[at[ind]] = True
        h = h[~ind]
        if BLOOM_HI[n] > 0:
            ins, _ = _isin_sorted(stop, h)
            elems.append(h[~ins])
    e = np.concatenate(elems).astype(np.uint64) if elems else np.zeros(0, np.uint64)
    k = int(min(KMAX, max(1, round(math.log(2) * nbloom / max(len(e), 1)))))
    bb = np.zeros(nbloom, bool)
    with np.errstate(over='ignore'):
        for j in range(k):
            x = (e * U(M3) + U(j * M1 & MASK)) & U(0xFFFFFFFF) if j else e
            bb[(x * U(nbloom) >> U(32)).astype(np.int64)] = True
    return bytes([k]) + np.packbits(np.concatenate([dbits, bb]), bitorder='little').tobytes()


_SH = {}
_QC = {}


def _checks(query, shared, k):
    if shared not in _SH:
        dic, stop = _parse(shared)
        _SH.clear(); _QC.clear()
        _SH[shared] = ({int(h): i for i, h in enumerate(dic.tolist())}, frozenset(stop.tolist()))
    dicmap, stop = _SH[shared]
    budget = BUDGET - math.ceil(len(shared) / PARTITIONS)
    nd = len(dicmap)
    nbloom = budget * 8 - 8 - nd
    cs = set()
    for n in LS:
        for h in _qh32(query, n):
            if h in dicmap:
                ps = (dicmap[h],)
            elif BLOOM_HI[n] > 0 and h not in stop:
                ps = []
                for j in range(k):
                    x = ((h * M3 + (j * M1 & MASK)) & 0xFFFFFFFF) if j else h
                    ps.append(nd + ((x * nbloom) >> 32))
            else:
                continue
            for p in ps:
                p += 8
                cs.add((p >> 3, 1 << (p & 7)))
    return tuple(cs)


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    k = summary[0]
    key = (query, k)
    checks = _QC.get(key)
    if checks is None or shared not in _SH:
        checks = _checks(query, shared, k)
        if len(_QC) > 200000:
            _QC.clear()
        _QC[key] = checks
    for i, m in checks:
        if not summary[i] & m:
            return False
    return True
