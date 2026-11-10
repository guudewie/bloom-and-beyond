import math, os
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = int(os.environ.get('STEP', 10))
STOP4 = float(os.environ.get('STOP4', 0.5))
LONG = tuple(int(x) for x in os.environ.get('LONG', '5,6,8').split(','))
LO = float(os.environ.get('LO', 0.05))
HI = float(os.environ.get('HI', 0.95))
M64 = (1 << 64) - 1
C1 = 0x9E3779B97F4A7C15
C2 = 0xC2B2AE3D27D4EB4F
C3 = 0x165667B19E3779F9


def gram_hash(buf, n):
    """64-bit hash of every n-gram (n<=16) of a uint8 array."""
    w = max(len(buf) - n + 1, 0)
    lo = np.zeros(w, dtype=np.uint64)
    for j in range(min(n, 8)):
        lo |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    h = lo * np.uint64(C1) + np.uint64(n * C3 & M64)
    if n > 8:
        hi = np.zeros(w, dtype=np.uint64)
        for j in range(8, n):
            hi |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * (j - 8))
        h = h ^ (hi * np.uint64(C2))
    h ^= h >> np.uint64(29)
    h *= np.uint64(C2)
    h ^= h >> np.uint64(32)
    return h


def q_hash(q, n):
    out = []
    for i in range(len(q) - n + 1):
        lo = int.from_bytes(q[i:i + min(n, 8)], 'little')
        h = (lo * C1 + (n * C3 & M64)) & M64
        if n > 8:
            hi = int.from_bytes(q[i + 8:i + n], 'little')
            h ^= (hi * C2) & M64
        h ^= h >> 29
        h = (h * C2) & M64
        h ^= h >> 32
        out.append(h)
    return out


def train(partitions):
    acc = {n: [] for n in (4,) + LONG}
    cnt = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        cnt += 1
        buf = np.frombuffer(text, dtype=np.uint8)
        for n in acc:
            acc[n].append(np.unique(gram_hash(buf, n) >> np.uint64(32)).astype(np.uint32))
    out = []
    g, c = np.unique(np.concatenate(acc[4]), return_counts=True)
    stop = g[c >= math.ceil(STOP4 * cnt)]
    allow = []
    for n in LONG:
        g, c = np.unique(np.concatenate(acc[n]), return_counts=True)
        allow.append(g[(c >= max(1, LO * cnt)) & (c < HI * cnt)])
    allow = np.unique(np.concatenate(allow)) if allow else np.zeros(0, np.uint32)
    return np.array([len(stop)], '<u4').tobytes() + stop.astype('<u4').tobytes() + allow.astype('<u4').tobytes()


def parse(shared):
    k = int(np.frombuffer(shared[:4], '<u4')[0])
    a = np.frombuffer(shared, '<u4')
    return a[1:1 + k], a[1 + k:]


def member(sorted_arr, x):
    if len(sorted_arr) == 0:
        return np.zeros(len(x), bool)
    at = np.minimum(np.searchsorted(sorted_arr, x), len(sorted_arr) - 1)
    return sorted_arr[at] == x


def build(text, shared):
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    stop, allow = parse(shared)
    buf = np.frombuffer(text, dtype=np.uint8)
    hs = []
    h = np.unique(gram_hash(buf, 4))
    hs.append(h[~member(stop, (h >> np.uint64(32)).astype(np.uint32))])
    for n in LONG:
        h = np.unique(gram_hash(buf, n))
        hs.append(h[member(allow, (h >> np.uint64(32)).astype(np.uint32))])
    h = np.concatenate(hs)
    bits = np.zeros(size, dtype=bool)
    bits[((h & np.uint64(0xFFFFFFFF)) % np.uint64(size)).astype(np.int64)] = True
    return np.packbits(bits, bitorder='little').tobytes()


_SH = {}
_Q = {}


def may_contain(summary, query, shared):
    key = (query, shared)
    pos = _Q.get(key)
    if pos is None:
        if shared not in _SH:
            stop, allow = parse(shared)
            _SH[shared] = (frozenset(stop.tolist()), frozenset(allow.tolist()))
        stop, allow = _SH[shared]
        size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
        pos = []
        for h in q_hash(query, 4):
            if (h >> 32) not in stop:
                pos.append((h & 0xFFFFFFFF) % size)
        for n in LONG:
            for h in q_hash(query, n):
                if (h >> 32) in allow:
                    pos.append((h & 0xFFFFFFFF) % size)
        pos = [(p >> 3, 1 << (p & 7)) for p in set(pos)]
        _Q[key] = pos
    for b, m in pos:
        if not summary[b] & m:
            return False
    return True
