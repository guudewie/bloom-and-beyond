import math, zlib
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
import os
_E = os.environ.get
STEP = int(_E('STEP', 20))
D_LENGTHS = tuple(int(x) for x in _E('DL', '4,5,6,8,10,12').split(','))
BLOOM_LENGTHS = tuple(int(x) for x in _E('BL', '4').split(','))
D_SIZE = int(_E('DS', 24000))
DF_LO = float(_E('LO', 0.03))
STOP_DF = float(_E('STOP', 0.9))
K = int(_E('K', 1))
MW = float(_E('MW', 1))
VT = float(_E('VT', 5e-5))
PW = float(_E("PW", 0))
P = 0x100000001B3
M64 = (1 << 64) - 1
C1 = 0xBF58476D1CE4E5B9
C2 = 0x94D049BB133111EB
ALL_LENGTHS = tuple(sorted(set(D_LENGTHS) | set(BLOOM_LENGTHS)))


def hashes(buf, n):
    w = len(buf) - n + 1
    if w <= 0:
        return np.zeros(0, np.uint64)
    h = np.full(w, n, dtype=np.uint64)
    for j in range(n):
        h = h * np.uint64(P) + buf[j:j + w]
    h ^= h >> np.uint64(31)
    h *= np.uint64(C1)
    h ^= h >> np.uint64(29)
    h *= np.uint64(C2)
    h ^= h >> np.uint64(32)
    return h


def py_hash(q, n):
    h = n
    for b in q:
        h = (h * P + b) & M64
    h ^= h >> 31
    h = (h * C1) & M64
    h ^= h >> 29
    h = (h * C2) & M64
    h ^= h >> 32
    return h


def key32(h):
    return (h >> np.uint64(32)).astype(np.uint32)


def train(partitions) -> bytes:
    per = {n: [] for n in ALL_LENGTHS}
    occ = {n: [] for n in ALL_LENGTHS}
    cnt = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        cnt += 1
        buf = np.frombuffer(text, dtype=np.uint8).astype(np.uint64)
        for n in ALL_LENGTHS:
            u, c = np.unique(key32(hashes(buf, n)), return_counts=True)
            per[n].append(u)
            occ[n].append(c.astype(np.uint32))
    cand_k, cand_v = [], []
    stop = []
    for n in ALL_LENGTHS:
        allk = np.concatenate(per[n]); allc = np.concatenate(occ[n])
        per[n] = occ[n] = None
        k, inv, df = np.unique(allk, return_inverse=True, return_counts=True)
        tot = np.bincount(inv, weights=allc)
        dff = df / cnt
        if n in D_LENGTHS:
            for lo, hi, wt in ((0.2, 2.0, 1.0), (0.01, 0.2, MW)):
                m = (dff > lo) & (dff <= hi)
                v = wt * tot[m] / tot[m].sum() * (1 - dff[m]) ** PW
                cand_k.append(k[m]); cand_v.append(v)
        if n in BLOOM_LENGTHS:
            stop.append(k[dff >= STOP_DF])
    ck = np.concatenate(cand_k); cv = np.concatenate(cand_v)
    d = np.unique(ck[cv >= VT])
    s = np.setdiff1d(np.unique(np.concatenate(stop)), d)
    blob = np.array([len(d), len(s)], dtype='<u4').tobytes() + d.astype('<u4').tobytes() + s.astype('<u4').tobytes()
    return zlib.compress(blob, 9)


_SH = {}


def parse(shared):
    r = _SH.get(shared)
    if r is None:
        blob = zlib.decompress(shared)
        nd, ns = np.frombuffer(blob[:8], '<u4')
        d = np.frombuffer(blob[8:8 + 4 * nd], '<u4')
        s = np.frombuffer(blob[8 + 4 * nd:8 + 4 * nd + 4 * ns], '<u4')
        bits = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
        r = (d, s, {int(x): i for i, x in enumerate(d.tolist())}, frozenset(s.tolist()), bits, {})
        _SH[shared] = r
    return r


def build(text: bytes, shared: bytes) -> bytes:
    d, s, dmap, sset, bits, _ = parse(shared)
    nd = len(d)
    mb = bits - nd
    out = np.zeros(bits, dtype=bool)
    buf = np.frombuffer(text, dtype=np.uint8).astype(np.uint64)
    for n in ALL_LENGTHS:
        h = hashes(buf, n)
        k = key32(h)
        if len(k) == 0:
            continue
        at = np.minimum(np.searchsorted(d, k), nd - 1)
        ind = d[at] == k
        out[at[ind]] = True
        if n in BLOOM_LENGTHS:
            rest = ~ind
            if len(s):
                at2 = np.minimum(np.searchsorted(s, k), len(s) - 1)
                rest &= s[at2] != k
            hb = h[rest]
            for c in range(K):
                pos = ((hb * np.uint64(C1 + 2 * c)) >> np.uint64(32)) % np.uint64(mb)
                out[nd + pos.astype(np.int64)] = True
    return np.packbits(out, bitorder='little').tobytes()


def plan(query, sh):
    d, s, dmap, sset, bits, _ = sh
    nd = len(d); mb = bits - nd
    tests = set()
    for n in ALL_LENGTHS:
        for i in range(len(query) - n + 1):
            h = py_hash(query[i:i + n], n)
            k = h >> 32
            j = dmap.get(k)
            if j is not None:
                tests.add(j)
            elif n in BLOOM_LENGTHS and k not in sset:
                for c in range(K):
                    tests.add(nd + ((((h * (C1 + 2 * c)) & M64) >> 32) % mb))
    return tuple((t >> 3, 1 << (t & 7)) for t in tests)


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    sh = _SH.get(shared) or parse(shared)
    cache = sh[5]
    t = cache.get(query)
    if t is None:
        t = cache[query] = plan(query, sh)
    for o, m in t:
        if not summary[o] & m:
            return False
    return True
