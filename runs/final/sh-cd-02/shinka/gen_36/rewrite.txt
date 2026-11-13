# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
DICT_FRAC = 0.35
DICT_MAX = 24000
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
             0xD6E8FEB86659FD93, 0xA0761D6478BD642F, 0xE7037ED1A0B428DB)


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)) for i, t in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    ns = len(sampled)
    thr = math.ceil(THRESHOLD * ns)
    stop = grams[counts >= thr]
    m = (counts < thr) & (counts >= DICT_FRAC * ns)
    rest, rc = grams[m], counts[m]
    order = np.argsort(-rc, kind="stable")[:DICT_MAX]
    dic = np.sort(rest[order])
    head = np.array([len(stop), len(dic)], dtype="<u4").tobytes()
    return head + stop.astype("<u4").tobytes() + dic.astype("<u4").tobytes()


class _Ctx:
    def __init__(self, shared):
        if len(shared) >= 8:
            ns, nd = (int(x) for x in np.frombuffer(shared[:8], dtype="<u4"))
            self.stop = np.frombuffer(shared[8:8 + 4 * ns], dtype="<u4").astype(np.uint64)
            self.dic = np.frombuffer(shared[8 + 4 * ns:8 + 4 * ns + 4 * nd],
                                     dtype="<u4").astype(np.uint64)
        else:
            self.stop = np.zeros(0, np.uint64)
            self.dic = np.zeros(0, np.uint64)
        self.dbytes = (len(self.dic) + 7) // 8
        self.size = (BUDGET_BYTES - 1 - self.dbytes - math.ceil(len(shared) / PARTITIONS)) * 8
        self._sets = None

    def sets(self):
        if self._sets is None:
            self._sets = (frozenset(self.stop.tolist()),
                          {c: i for i, c in enumerate(self.dic.tolist())})
        return self._sets


_CTX = {}


def _ctx(shared):
    c = _CTX.get(shared)
    if c is None:
        c = _Ctx(shared)
        _CTX[shared] = c
    return c


def build(text: bytes, shared: bytes = b"") -> bytes:
    cx = _ctx(shared)
    stop, dic, size = cx.stop, cx.dic, cx.size
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    dbits = np.zeros(cx.dbytes * 8, dtype=bool)
    if len(dic) and len(codes):
        at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
        hit = dic[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    n = max(len(codes), 1)
    best, k = 2.0, 1
    for kk in range(1, len(CONSTANTS) + 1):
        fp = (1 - math.exp(-kk * n / size)) ** kk
        if fp < best:
            best, k = fp, kk
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS[:k]:
        pos = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


def may_contain(summary: bytes, query: bytes, shared: bytes = b"") -> bool:
    if len(query) < N:
        return True
    cx = _ctx(shared)
    stop, dmap = cx.sets()
    size = cx.size
    k = summary[0]
    off = 1 + cx.dbytes
    others = []
    seen = set()
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in seen or code in stop:
            continue
        seen.add(code)
        j = dmap.get(code)
        if j is not None:
            if not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
        else:
            others.append(code)
    for code in others:
        for constant in CONSTANTS[:k]:
            p = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[off + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END