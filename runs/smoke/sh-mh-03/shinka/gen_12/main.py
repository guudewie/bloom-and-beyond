# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 2
N = 4
THRESHOLD = 0.99
MID = 27000
CONST = 0x9E3779B97F4A7C15
CHUNK = 150


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - N + 1, 0)
    codes = np.zeros(w, dtype=np.uint32)
    for j in range(N):
        codes |= buf[j:j + w].astype(np.uint32) << np.uint32(8 * j)
    return codes


class FreqCounter:
    def __init__(self):
        self.g = np.zeros(0, np.uint32)
        self.c = np.zeros(0, np.int64)
        self.pending = []
        self.n = 0

    def add(self, text):
        self.pending.append(np.unique(codes_of(text)))
        self.n += 1
        if len(self.pending) >= CHUNK:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        g, c = np.unique(np.concatenate(self.pending), return_counts=True)
        self.pending = []
        allg = np.concatenate([self.g, g])
        allc = np.concatenate([self.c, c.astype(np.int64)])
        self.g, inv = np.unique(allg, return_inverse=True)
        self.c = np.bincount(inv, weights=allc, minlength=len(self.g)).astype(np.int64)


class Tiers:
    def __init__(self, stop, mid):
        self.stop = stop
        self.mid = mid

    @staticmethod
    def learn(counter):
        counter.flush()
        thr = max(1, math.ceil(THRESHOLD * counter.n))
        grams, counts = counter.g, counter.c
        stop = grams[counts >= thr]
        rest = counts < thr
        g2, c2 = grams[rest], counts[rest]
        order = np.argsort(-c2, kind="stable")[:MID]
        return Tiers(np.sort(stop).astype(np.uint32), np.sort(g2[order]).astype(np.uint32))

    def encode(self):
        head = np.array([len(self.stop), len(self.mid)], dtype="<u4")
        return head.tobytes() + self.stop.astype("<u4").tobytes() + self.mid.astype("<u4").tobytes()

    @staticmethod
    def decode(shared):
        if not shared:
            return Tiers(np.zeros(0, np.uint32), np.zeros(0, np.uint32))
        ns, nm = (int(x) for x in np.frombuffer(shared[:8], dtype="<u4"))
        stop = np.frombuffer(shared, dtype="<u4", count=ns, offset=8).astype(np.uint32)
        mid = np.frombuffer(shared, dtype="<u4", count=nm, offset=8 + 4 * ns).astype(np.uint32)
        return Tiers(stop, mid)


class Layout:
    def __init__(self, shared, n_mid):
        total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
        self.mbytes = (n_mid + 7) // 8
        self.size = (total - self.mbytes) * 8


def member(sorted_arr, codes):
    if len(sorted_arr) == 0:
        return np.zeros(len(codes), bool), np.zeros(len(codes), np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def train(partitions) -> bytes:
    fc = FreqCounter()
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            fc.add(text)
    return Tiers.learn(fc).encode()


def build(text: bytes, shared: bytes) -> bytes:
    t = Tiers.decode(shared)
    lay = Layout(shared, len(t.mid))
    codes = np.unique(codes_of(text))
    isstop, _ = member(t.stop, codes)
    codes = codes[~isstop]
    ismid, at = member(t.mid, codes)
    mbits = np.zeros(lay.mbytes * 8, dtype=bool)
    mbits[at[ismid]] = True
    codes = codes[~ismid].astype(np.uint64)
    bits = np.zeros(lay.size, dtype=bool)
    pos = ((codes * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(lay.size)
    bits[pos.astype(np.int64)] = True
    return (np.packbits(mbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_CACHE = {}


def _ctx(shared):
    c = _CACHE.get(shared)
    if c is None:
        t = Tiers.decode(shared)
        lay = Layout(shared, len(t.mid))
        c = (frozenset(t.stop.tolist()),
             {g: i for i, g in enumerate(t.mid.tolist())},
             lay.mbytes, lay.size)
        _CACHE[shared] = c
    return c


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    stop, mid, mbytes, size = _ctx(shared)
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = mid.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * CONST) % (1 << 64)) >> 32) % size
        if not (summary[mbytes + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END
