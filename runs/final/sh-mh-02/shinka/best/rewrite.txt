# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 5
N = 4
THRESHOLD = 0.9
MID_LO = 0.04
MID_CAP = 20000
M5_CAP = 10000
STEP5 = 10
CONST = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _five(text, raw, stop):
    if len(stop) == 0 or len(raw) < 2:
        return np.zeros(0, np.uint64)
    buf = np.frombuffer(text, dtype=np.uint8)
    r = raw[:-1]
    a = np.minimum(np.searchsorted(stop, r), len(stop) - 1)
    idx = np.nonzero(stop[a] == r)[0]
    return np.unique(r[idx] | (buf[idx + 4].astype(np.uint64) << np.uint64(32)))


def train(partitions) -> bytes:
    sampled = []
    early = []
    pstop = None
    five = []
    n5 = 0
    for i, t in enumerate(partitions):
        raw = codes_of(t)
        u = None
        if i < 40:
            u = np.unique(raw)
            early.append(u)
            if i == 39:
                g, c = np.unique(np.concatenate(early), return_counts=True)
                pstop = g[c >= 32]
                early = None
        if i % STEP == 0:
            if u is None:
                u = np.unique(raw)
            sampled.append(u.astype(np.uint32))
        if pstop is not None and i % STEP5 == 0:
            five.append(_five(t, raw, pstop))
            n5 += 1
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    n = len(sampled)
    hi = math.ceil(THRESHOLD * n)
    stop = grams[counts >= hi]
    m5 = np.zeros(0, np.uint64)
    if five and n5:
        g5, c5 = np.unique(np.concatenate(five), return_counts=True)
        pre = g5 & np.uint64(0xFFFFFFFF)
        st64 = stop.astype(np.uint64)
        if len(st64):
            a = np.minimum(np.searchsorted(st64, pre), len(st64) - 1)
            ok = st64[a] == pre
        else:
            ok = np.zeros(len(g5), bool)
        ok &= (c5 >= math.ceil(MID_LO * n5)) & (c5 < math.ceil(THRESHOLD * n5))
        g5, c5 = g5[ok], c5[ok]
        if len(g5) > M5_CAP:
            g5 = g5[np.argsort(-c5, kind="stable")[:M5_CAP]]
        m5 = np.sort(g5)
    sel = (counts < hi) & (counts >= math.ceil(MID_LO * n))
    mg, mc = grams[sel], counts[sel]
    if len(mg) > MID_CAP:
        mg = mg[np.argsort(-mc, kind="stable")[:MID_CAP]]
    mid = np.sort(mg)
    return (len(stop).to_bytes(4, "little") + len(m5).to_bytes(4, "little")
            + stop.astype("<u4").tobytes() + m5.astype("<u8").tobytes()
            + mid.astype("<u4").tobytes())


def _parse(shared: bytes):
    if not shared:
        e = np.zeros(0, np.uint64)
        return e, e, e
    ns = int.from_bytes(shared[:4], "little")
    n5 = int.from_bytes(shared[4:8], "little")
    stop = np.frombuffer(shared, dtype="<u4", count=ns, offset=8).astype(np.uint64)
    m5 = np.frombuffer(shared, dtype="<u8", count=n5, offset=8 + 4 * ns).astype(np.uint64)
    mid = np.frombuffer(shared, dtype="<u4", offset=8 + 4 * ns + 8 * n5).astype(np.uint64)
    return stop, mid, m5


def _sizes(shared: bytes, nmid: int):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    mbytes = (nmid + 7) // 8
    return mbytes, (total - mbytes) * 8


def build(text: bytes, shared: bytes) -> bytes:
    stop, mid, m5 = _parse(shared)
    nm = len(mid)
    mbytes, size = _sizes(shared, nm + len(m5))
    raw = codes_of(text)
    codes = np.unique(raw)
    mbits = np.zeros(mbytes * 8, dtype=bool)
    if len(m5):
        f = _five(text, raw, stop)
        if len(f):
            at = np.minimum(np.searchsorted(m5, f), len(m5) - 1)
            hit = m5[at] == f
            mbits[nm + at[hit]] = True
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    if len(mid) and len(codes):
        at = np.minimum(np.searchsorted(mid, codes), len(mid) - 1)
        hit = mid[at] == codes
        mbits[at[hit]] = True
        codes = codes[~hit]
    head = np.packbits(mbits, bitorder="little").tobytes()
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        pos = ((codes * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return head + np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        s, m, f = _parse(shared)
        _CACHE[shared] = (frozenset(s.tolist()),
                          {c: j for j, c in enumerate(m.tolist())},
                          _sizes(shared, len(m) + len(f)),
                          {c: j + len(m) for j, c in enumerate(f.tolist())})
    stop, mid, (mbytes, size), m5 = _CACHE[shared]
    lq = len(query)
    for i in range(lq - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            if i + 4 < lq:
                j = m5.get(code | (query[i + 4] << 32))
                if j is not None and not (summary[j >> 3] >> (j & 7)) & 1:
                    return False
            continue
        j = mid.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        position = (((code * CONST) % (1 << 64)) >> 32) % size
        p = mbytes + (position >> 3)
        if not (summary[p] >> (position & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END