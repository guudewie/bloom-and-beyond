import math, os, zlib
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
_E = os.environ.get
STEP = int(_E('STEP', 10))
COMP = [tuple(int(y) for y in x.split(':')) for x in _E('COMP', '4:3').split(',')]
LEVELS = tuple(float(x) for x in _E('LEV', '0.01,0.05,0.2,0.5,0.9').split(','))  # last = stop
NB = 4
P = 0x100000001B3
M64 = (1 << 64) - 1
M32 = (1 << 32) - 1
C1 = 0xBF58476D1CE4E5B9
C2 = 0x94D049BB133111EB
STOPC = len(LEVELS)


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


def train(partitions) -> bytes:
    per = []
    cnt = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        cnt += 1
        buf = np.frombuffer(text, dtype=np.uint8).astype(np.uint64)
        per.append(np.unique((hashes(buf, NB) >> np.uint64(32)).astype(np.uint32)))
    k, df = np.unique(np.concatenate(per), return_counts=True)
    df = df / cnt
    parts = []
    for c in range(1, len(LEVELS) + 1):
        lo = LEVELS[c - 1]
        hi = LEVELS[c] if c < len(LEVELS) else 2
        parts.append(k[(df >= lo) & (df < hi)].astype('<u4'))
    head = np.array([len(p) for p in parts], '<u4').tobytes()
    return zlib.compress(head + b''.join(p.tobytes() for p in parts), 9)


_SH = {}


def parse(shared):
    r = _SH.get(shared)
    if r is None:
        blob = zlib.decompress(shared)
        L = len(LEVELS)
        lens = np.frombuffer(blob[:4 * L], '<u4')
        ks, cs, off = [], [], 4 * L
        for c, l in enumerate(lens):
            ks.append(np.frombuffer(blob[off:off + 4 * l], '<u4')); off += 4 * l
            cs.append(np.full(l, c + 1, np.uint8))
        k = np.concatenate(ks); cl = np.concatenate(cs)
        o = np.argsort(k); k = k[o]; cl = cl[o]
        bits = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
        r = (k, cl, dict(zip(k.tolist(), cl.tolist())), bits, {})
        _SH[shared] = r
    return r


def classes4(h4, k, cl):
    q = (h4 >> np.uint64(32)).astype(np.uint32)
    if len(k) == 0 or len(q) == 0:
        return np.zeros(len(q), np.uint64)
    at = np.minimum(np.searchsorted(k, q), len(k) - 1)
    return np.where(k[at] == q, cl[at], 0).astype(np.uint64)


def winmin(a, w):
    m = a[:len(a) - w + 1].copy()
    for j in range(1, w):
        np.minimum(m, a[j:len(a) - w + 1 + j], out=m)
    return m


def build(text: bytes, shared: bytes) -> bytes:
    k, cl, _, bits, _ = parse(shared)
    out = np.zeros(bits, dtype=bool)
    buf = np.frombuffer(text, dtype=np.uint8).astype(np.uint64)
    c4 = classes4(hashes(buf, NB), k, cl)
    for ci, (n, w) in enumerate(COMP):
        h = hashes(buf, n)
        if len(h) < w:
            continue
        c = winmin(c4, n - NB + 1) if n > NB else c4
        key = (c << np.uint64(32)) | (h & np.uint64(M32))
        mins = np.unique(winmin(key, w))
        mins = mins[(mins >> np.uint64(32)) < np.uint64(STOPC)]
        lo = mins & np.uint64(M32)
        pos = (((lo + np.uint64(ci * 0x9E3779B9)) * np.uint64(C2)) >> np.uint64(20)) % np.uint64(bits)
        out[pos.astype(np.int64)] = True
    return np.packbits(out, bitorder='little').tobytes()


def plan(query, sh):
    k, cl, cmap, bits, _ = sh
    tests = set()
    c4 = [cmap.get(py_hash(query[i:i + NB], NB) >> 32, 0) for i in range(len(query) - NB + 1)]
    for ci, (n, w) in enumerate(COMP):
        g = len(query) - n + 1
        if g < w:
            continue
        keys = []
        for i in range(g):
            c = min(c4[i:i + n - NB + 1])
            keys.append((c << 32) | (py_hash(query[i:i + n], n) & M32))
        for i in range(g - w + 1):
            m = min(keys[i:i + w])
            if (m >> 32) >= STOPC:
                continue
            lo = m & M32
            tests.add(((((lo + ci * 0x9E3779B9) * C2) & M64) >> 20) % bits)
    return tuple((t >> 3, 1 << (t & 7)) for t in tests)


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    sh = _SH.get(shared) or parse(shared)
    cache = sh[4]
    t = cache.get(query)
    if t is None:
        t = cache[query] = plan(query, sh)
    for o, m in t:
        if not summary[o] & m:
            return False
    return True
