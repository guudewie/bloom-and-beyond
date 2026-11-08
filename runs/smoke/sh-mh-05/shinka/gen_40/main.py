# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.95
DLOW = 0.2
DMAX = 20000
HASH = 0x9E3779B97F4A7C15
M64 = (1 << 64) - 1


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)) for i, t in enumerate(partitions) if i % STEP == 0]
    if not sampled:
        return b""
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    n = len(sampled)
    stopm = counts >= math.ceil(THRESHOLD * n)
    stop = grams[stopm]
    mid = (~stopm) & (counts >= max(1, math.ceil(DLOW * n)))
    mg, mc = grams[mid], counts[mid]
    if len(mg) > DMAX:
        mg = mg[np.argsort(-mc, kind="stable")[:DMAX]]
    mg = np.sort(mg)
    header = np.array([len(stop), len(mg), 3], dtype="<u4").tobytes()
    return header + stop.astype("<u4").tobytes() + mg.astype("<u4").tobytes()


class Model:
    def __init__(self, shared: bytes):
        self.total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
        if shared:
            h = np.frombuffer(shared[:12], dtype="<u4")
            ns, nd = int(h[0]), int(h[1])
            arr = np.frombuffer(shared[12:], dtype="<u4")
            self.stop = arr[:ns].astype(np.uint64)
            self.dic = arr[ns:ns + nd].astype(np.uint64)
        else:
            self.stop = np.zeros(0, np.uint64)
            self.dic = np.zeros(0, np.uint64)
        self.dbytes = (len(self.dic) + 7) // 8
        self.size = (self.total - self.dbytes) * 8
        self._stopset = None
        self._dicmap = None
        self._plans = {}


def _lookup(table, codes):
    if not len(table) or not len(codes):
        return np.zeros(len(codes), bool), np.zeros(len(codes), np.int64)
    at = np.minimum(np.searchsorted(table, codes), len(table) - 1)
    return table[at] == codes, at


def encode(m: Model, text: bytes) -> bytes:
    allc = codes_of(text)
    codes = np.unique(allc)
    hit, _ = _lookup(m.stop, codes)
    codes = codes[~hit]
    dbits = np.zeros(m.dbytes * 8, dtype=bool)
    hit, at = _lookup(m.dic, codes)
    dbits[at[hit]] = True
    bits = np.zeros(m.size, dtype=bool)
    buf = np.frombuffer(text, dtype=np.uint8)
    if len(allc) > 1:
        lead = allc[:-1]
        nxt = buf[N:N + len(lead)].astype(np.uint64)
        s, _ = _lookup(m.stop, lead)
        d, _ = _lookup(m.dic, lead)
        rare = ~(s | d)
        g5 = np.unique(lead[rare] | (nxt[rare] << np.uint64(32)))
        if len(g5):
            pos = ((g5 * np.uint64(HASH)) >> np.uint64(32)) % np.uint64(m.size)
            bits[pos.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


def plan(m: Model, query: bytes):
    p = m._plans.get(query)
    if p is not None:
        return p
    if m._stopset is None:
        m._stopset = frozenset(m.stop.tolist())
        m._dicmap = {c: i for i, c in enumerate(m.dic.tolist())}
    tests = set()
    base = m.dbytes * 8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in m._stopset:
            continue
        j = m._dicmap.get(code)
        if j is None:
            if i + N >= len(query):
                continue
            c5 = code | (query[i + N] << 32)
            j = base + ((((c5 * HASH) & M64) >> 32) % m.size)
        tests.add(j)
    p = tuple((b >> 3, 1 << (b & 7)) for b in sorted(tests))
    m._plans[query] = p
    return p


_MODELS = {}


def model_of(shared: bytes) -> Model:
    m = _MODELS.get(shared)
    if m is None:
        m = Model(shared)
        _MODELS[shared] = m
    return m


def build(text: bytes, shared: bytes = b"") -> bytes:
    return encode(model_of(shared), text)


def may_contain(summary: bytes, query: bytes, shared: bytes = b"") -> bool:
    for byte, mask in plan(model_of(shared), query):
        if not summary[byte] & mask:
            return False
    return True
# EVOLVE-BLOCK-END