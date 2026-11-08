import math
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 5
# (n, df threshold: grams in >= this share of partitions are stop-listed)
LENGTHS = ((4, 0.5), (6, 0.2))
K = 1
B = 0x9E3779B97F4A7C15 | 1
M64 = (1 << 64) - 1


def hashes(data, n):
    a = np.frombuffer(data, np.uint8).astype(np.uint64)
    w = len(a) - n + 1
    if w <= 0:
        return np.zeros(0, np.uint64)
    h = np.zeros(w, np.uint64)
    for j in range(n):
        h = h * np.uint64(B) + a[j:j + w] + np.uint64(n * 1000 + 1)
    h ^= h >> np.uint64(29)
    h *= np.uint64(0xBF58476D1CE4E5B9)
    h ^= h >> np.uint64(32)
    return h


def py_hash(q, n):
    h = 0
    for c in q:
        h = (h * B + c + n * 1000 + 1) & M64
    h ^= h >> 29
    h = (h * 0xBF58476D1CE4E5B9) & M64
    h ^= h >> 32
    return h


def train(partitions):
    acc = {n: [] for n, _ in LENGTHS}
    cnt = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        cnt += 1
        for n, _ in LENGTHS:
            acc[n].append(np.unique(hashes(text, n) >> np.uint64(32)).astype(np.uint32))
    out = []
    for n, t in LENGTHS:
        g, c = np.unique(np.concatenate(acc[n]), return_counts=True)
        out.append(g[c >= math.ceil(t * cnt)])
    head = np.array([len(x) for x in out], dtype="<u4")
    return head.tobytes() + b"".join(x.astype("<u4").tobytes() for x in out)


def parse(shared):
    k = len(LENGTHS)
    head = np.frombuffer(shared[:4 * k], "<u4")
    stops, off = [], 4 * k
    for c in head:
        stops.append(np.frombuffer(shared[off:off + 4 * c], "<u4"))
        off += 4 * int(c)
    return stops


def positions(h, size):
    return [((h * C) & M64) >> 32 for C in (0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x27D4EB2F165667C5)[:K]]


def build(text, shared):
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    stops = parse(shared)
    bits = np.zeros(size, dtype=bool)
    for (n, _), stop in zip(LENGTHS, stops):
        h = np.unique(hashes(text, n))
        top = (h >> np.uint64(32)).astype(np.uint32)
        if len(stop):
            at = np.minimum(np.searchsorted(stop, top), len(stop) - 1)
            h = h[stop[at] != top]
        for C in (0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x27D4EB2F165667C5)[:K]:
            p = ((h * np.uint64(C)) >> np.uint64(32)) % np.uint64(size)
            bits[p.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def probes(query, shared):
    key = (query, len(shared))
    r = _CACHE.get(key)
    if r is None:
        st = _CACHE.get(shared)
        if st is None:
            st = _CACHE[shared] = [frozenset(s.tolist()) for s in parse(shared)]
        size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
        r = []
        for (n, _), stop in zip(LENGTHS, st):
            for i in range(len(query) - n + 1):
                h = py_hash(query[i:i + n], n)
                if (h >> 32) in stop:
                    continue
                for C in (0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x27D4EB2F165667C5)[:K]:
                    p = (((h * C) & M64) >> 32) % size
                    r.append((p >> 3, 1 << (p & 7)))
        r = tuple(dict.fromkeys(r))
        _CACHE[key] = r
    return r


def may_contain(summary, query, shared):
    for byte, mask in probes(query, shared):
        if not summary[byte] & mask:
            return False
    return True
