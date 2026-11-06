import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 2
V4 = 20000
V6 = 10000
T0 = 0.99
MUL = 0x9E3779B97F4A7C15


def codes_of(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


class Counter:
    def __init__(self):
        self.keys = np.zeros(0, dtype=np.uint64)
        self.cnts = np.zeros(0, dtype=np.int64)
        self.pend = []

    def add(self, u):
        self.pend.append(u)
        if len(self.pend) >= 100:
            self.merge()

    def merge(self):
        if not self.pend:
            return
        a = np.concatenate(self.pend + [self.keys])
        w = np.concatenate([np.ones(sum(len(p) for p in self.pend), dtype=np.int64), self.cnts])
        o = np.argsort(a, kind="stable")
        a = a[o]
        w = w[o]
        first = np.concatenate([[True], a[1:] != a[:-1]])
        idx = np.flatnonzero(first)
        self.keys = a[idx]
        self.cnts = np.add.reduceat(w, idx)
        self.pend = []
        # prune singletons-so-far is unsound for counts; keep all but cap memory for 6-grams
        if len(self.keys) > 6_000_000:
            keep = self.cnts >= 2
            self.keys = self.keys[keep]
            self.cnts = self.cnts[keep]


def train(partitions) -> bytes:
    c4 = Counter()
    c6 = Counter()
    used = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        used += 1
        c4.add(np.unique(codes_of(text, 4)))
        c6.add(np.unique(codes_of(text, 6)))
    c4.merge()
    c6.merge()
    lim = math.ceil(T0 * used)
    stop = c4.keys[c4.cnts >= lim]
    cand = np.flatnonzero(c4.cnts < lim)
    cand = cand[np.argsort(-c4.cnts[cand], kind="stable")][:V4]
    v4 = np.sort(c4.keys[cand])
    cand = np.argsort(-c6.cnts, kind="stable")[:V6]
    v6 = np.sort(c6.keys[cand])
    head = np.array([len(stop), len(v4), len(v6)], dtype="<u4").tobytes()
    v6b = np.frombuffer(v6.astype("<u8").tobytes(), dtype=np.uint8).reshape(-1, 8)[:, :6].tobytes()
    return head + stop.astype("<u4").tobytes() + v4.astype("<u4").tobytes() + v6b


def _parse(shared):
    ns, n4, n6 = (int(x) for x in np.frombuffer(shared[:12], dtype="<u4"))
    o = 12
    stop = np.frombuffer(shared[o:o + 4 * ns], dtype="<u4").astype(np.uint64); o += 4 * ns
    v4 = np.frombuffer(shared[o:o + 4 * n4], dtype="<u4").astype(np.uint64); o += 4 * n4
    raw = np.frombuffer(shared[o:o + 6 * n6], dtype=np.uint8).reshape(-1, 6)
    pad = np.zeros((n6, 8), dtype=np.uint8)
    pad[:, :6] = raw
    v6 = pad.view("<u8").reshape(-1).astype(np.uint64)
    return stop, v4, v6


def _size(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8


def _lookup(codes, vocab, base, out):
    if len(vocab) == 0:
        return np.zeros(len(codes), dtype=bool)
    i = np.minimum(np.searchsorted(vocab, codes), len(vocab) - 1)
    isv = vocab[i] == codes
    out[isv] = base + i[isv]
    return isv


def build(text: bytes, shared: bytes) -> bytes:
    size = _size(shared)
    stop, v4, v6 = _parse(shared)
    bits = np.zeros(size, dtype=bool)
    u = np.unique(codes_of(text, 4))
    out = np.full(len(u), -1, dtype=np.int64)
    isv = _lookup(u, v4, 0, out)
    iss = np.zeros(len(u), dtype=bool)
    if len(stop):
        j = np.minimum(np.searchsorted(stop, u), len(stop) - 1)
        iss = stop[j] == u
    rest = ~isv & ~iss
    nb = size - len(v4) - len(v6)
    base = len(v4) + len(v6)
    out[rest] = base + (((u[rest] * np.uint64(MUL)) >> np.uint64(32)) % np.uint64(nb)).astype(np.int64)
    bits[out[out >= 0]] = True
    u6 = np.unique(codes_of(text, 6))
    o6 = np.full(len(u6), -1, dtype=np.int64)
    _lookup(u6, v6, len(v4), o6)
    bits[o6[o6 >= 0]] = True
    return np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        stop, v4, v6 = _parse(shared)
        _CACHE.clear()
        _CACHE[shared] = (frozenset(stop.tolist()), {int(c): i for i, c in enumerate(v4.tolist())},
                          {int(c): len(v4) + i for i, c in enumerate(v6.tolist())},
                          len(v4) + len(v6), _size(shared))
    stop, d4, d6, base, size = _CACHE[shared]
    nb = size - base
    L = len(query)
    for i in range(L - 5):
        p = d6.get(int.from_bytes(query[i:i + 6], "little"))
        if p is not None and not (summary[p >> 3] >> (p & 7)) & 1:
            return False
    for i in range(L - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        p = d4.get(code)
        if p is None:
            p = base + (((code * MUL) % (1 << 64)) >> 32) % nb
        if not (summary[p >> 3] >> (p & 7)) & 1:
            return False
    return True
