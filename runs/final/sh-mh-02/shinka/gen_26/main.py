# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 5
N = 4
THRESHOLD = 0.9
MID_LO = 0.04
MID_CAP = 26000
CONST = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)).astype(np.uint32)
               for i, t in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    n = len(sampled)
    hi = math.ceil(THRESHOLD * n)
    stop = grams[counts >= hi]
    sel = (counts < hi) & (counts >= math.ceil(MID_LO * n))
    mg, mc = grams[sel], counts[sel]
    if len(mg) > MID_CAP:
        mg = mg[np.argsort(-mc, kind="stable")[:MID_CAP]]
    mid = np.sort(mg)
    return (len(stop).to_bytes(4, "little") + stop.astype("<u4").tobytes()
            + mid.astype("<u4").tobytes())


def _parse(shared: bytes):
    if not shared:
        return np.zeros(0, np.uint64), np.zeros(0, np.uint64)
    ns = int.from_bytes(shared[:4], "little")
    stop = np.frombuffer(shared, dtype="<u4", count=ns, offset=4).astype(np.uint64)
    mid = np.frombuffer(shared, dtype="<u4", offset=4 + 4 * ns).astype(np.uint64)
    return stop, mid


def _sizes(shared: bytes, nmid: int):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    mbytes = (nmid + 7) // 8
    return mbytes, (total - mbytes) * 8


def build(text: bytes, shared: bytes) -> bytes:
    stop, mid = _parse(shared)
    mbytes, size = _sizes(shared, len(mid))
    raw = codes_of(text)
    codes = np.unique(raw)
    ext = np.zeros(0, np.uint64)
    if len(stop) and len(raw) > 1:
        buf = np.frombuffer(text, dtype=np.uint8)
        r = raw[:-1]
        a = np.minimum(np.searchsorted(stop, r), len(stop) - 1)
        isst = stop[a] == r
        idx = np.nonzero(isst)[0]
        ext = np.unique(r[idx] | (buf[idx + 4].astype(np.uint64) << np.uint64(32))
                        | np.uint64(1 << 62))
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    mbits = np.zeros(mbytes * 8, dtype=bool)
    if len(mid) and len(codes):
        at = np.minimum(np.searchsorted(mid, codes), len(mid) - 1)
        hit = mid[at] == codes
        mbits[at[hit]] = True
        codes = codes[~hit]
    head = np.packbits(mbits, bitorder="little").tobytes()
    bits = np.zeros(size, dtype=bool)
    codes = np.concatenate([codes, ext])
    if len(codes):
        pos = ((codes * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return head + np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        s, m = _parse(shared)
        _CACHE[shared] = (frozenset(s.tolist()),
                          {c: j for j, c in enumerate(m.tolist())},
                          _sizes(shared, len(m)))
    stop, mid, (mbytes, size) = _CACHE[shared]
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            if i + 4 < len(query):
                c5 = code | (query[i + 4] << 32) | (1 << 62)
                position = (((c5 * CONST) % (1 << 64)) >> 32) % size
                p = mbytes + (position >> 3)
                if not (summary[p] >> (position & 7)) & 1:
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