# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
MID_LO = 0.15
MID_CAP = 20000
CONST = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)).astype(np.uint32)
               for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    n = len(sampled)
    sel = counts >= math.ceil(MID_LO * n)
    mg, mc = grams[sel], counts[sel]
    if len(mg) > MID_CAP:
        mg = mg[np.argsort(-mc, kind="stable")[:MID_CAP]]
    return np.sort(mg).astype("<u4").tobytes()


def _sizes(shared: bytes, nmid: int):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    mbytes = (nmid + 7) // 8
    return mbytes, (total - mbytes) * 8


def build(text: bytes, shared: bytes) -> bytes:
    mid = np.frombuffer(shared, dtype="<u4").astype(np.uint64)
    mbytes, size = _sizes(shared, len(mid))
    codes = np.unique(codes_of(text))
    mbits = np.zeros(mbytes * 8, dtype=bool)
    if len(mid) and len(codes):
        at = np.minimum(np.searchsorted(mid, codes), len(mid) - 1)
        hit = mid[at] == codes
        mbits[at[hit]] = True
        codes = codes[~hit]
    head = np.packbits(mbits, bitorder="little").tobytes()
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        positions = ((codes * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return head + np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        m = np.frombuffer(shared, dtype="<u4").tolist()
        _CACHE[shared] = ({c: j for j, c in enumerate(m)}, _sizes(shared, len(m)))
    mid, (mbytes, size) = _CACHE[shared]
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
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