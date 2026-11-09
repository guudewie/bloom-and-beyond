import math, os
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
_E = os.environ.get
STEP = int(_E('STEP', 10))
# components: n:rate:stopdf
COMP = [tuple(float(y) for y in x.split(':')) for x in _E('COMP', '4:1:0.9').split(',')]
COMP = [(int(n), r, s) for n, r, s in COMP]
P = 0x100000001B3
M64 = (1 << 64) - 1
C1 = 0xBF58476D1CE4E5B9
C2 = 0x94D049BB133111EB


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


def sel(h, rate):
    return (h & np.uint64(0xFFFF)) < np.uint64(int(rate * 65536))


def train(partitions) -> bytes:
    per = {c: [] for c in COMP}
    cnt = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        cnt += 1
        buf = np.frombuffer(text, dtype=np.uint8).astype(np.uint64)
        for c in COMP:
            if c[2] >= 1:
                continue
            h = hashes(buf, c[0])
            h = h[sel(h, c[1])]
            per[c].append(np.unique((h >> np.uint64(32)).astype(np.uint32)))
    stop = []
    for c in COMP:
        if c[2] >= 1:
            continue
        k, df = np.unique(np.concatenate(per[c]), return_counts=True)
        stop.append(k[df >= c[2] * cnt])
    return np.unique(np.concatenate(stop)).astype('<u4').tobytes() if stop else b''


_SH = {}


def parse(shared):
    r = _SH.get(shared)
    if r is None:
        s = np.frombuffer(shared, '<u4')
        bits = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
        r = (s, frozenset(s.tolist()), bits, {})
        _SH[shared] = r
    return r


def build(text: bytes, shared: bytes) -> bytes:
    s, sset, bits, _ = parse(shared)
    out = np.zeros(bits, dtype=bool)
    buf = np.frombuffer(text, dtype=np.uint8).astype(np.uint64)
    for n, rate, _ in COMP:
        h = hashes(buf, n)
        h = h[sel(h, rate)]
        if len(s) and len(h):
            k = (h >> np.uint64(32)).astype(np.uint32)
            at = np.minimum(np.searchsorted(s, k), len(s) - 1)
            h = h[s[at] != k]
        pos = ((h >> np.uint64(16)) * np.uint64(C1) >> np.uint64(32)) % np.uint64(bits)
        out[pos.astype(np.int64)] = True
    return np.packbits(out, bitorder='little').tobytes()


def plan(query, sh):
    s, sset, bits, _ = sh
    tests = set()
    for n, rate, _ in COMP:
        thr = int(rate * 65536)
        for i in range(len(query) - n + 1):
            h = py_hash(query[i:i + n], n)
            if (h & 0xFFFF) >= thr or (h >> 32) in sset:
                continue
            tests.add(((((h >> 16) * C1) & M64) >> 32) % bits)
    return tuple((t >> 3, 1 << (t & 7)) for t in tests)


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    sh = _SH.get(shared) or parse(shared)
    cache = sh[3]
    t = cache.get(query)
    if t is None:
        t = cache[query] = plan(query, sh)
    for o, m in t:
        if not summary[o] & m:
            return False
    return True
