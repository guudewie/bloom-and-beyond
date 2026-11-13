# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLDS = (0.99, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5)
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93)
PEN = 20000.0


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    if not sampled:
        return b""
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    s = len(sampled)
    keep = counts >= math.ceil(THRESHOLDS[-1] * s)
    grams, counts = grams[keep], counts[keep]
    order = np.argsort(-counts, kind="stable")
    grams, counts = grams[order], counts[order]
    cuts = [int(np.sum(counts >= math.ceil(t * s))) for t in THRESHOLDS]
    return np.array(cuts, dtype="<u4").tobytes() + grams.astype("<u8").tobytes()


_CACHE = {}


def _parse(shared):
    if shared not in _CACHE:
        nt = len(THRESHOLDS)
        if len(shared) < 4 * nt:
            cuts = [0] * nt
            grams = np.zeros(0, dtype=np.uint64)
        else:
            cuts = np.frombuffer(shared[:4 * nt], dtype="<u4").tolist()
            grams = np.frombuffer(shared[4 * nt:], dtype="<u8").astype(np.uint64)
        rank = {g: i for i, g in enumerate(grams.tolist())}
        order = np.argsort(grams)
        _CACHE[shared] = (cuts, grams[order], order.astype(np.int64), rank)
    return _CACHE[shared]


def _size(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - 1) * 8


def build(text: bytes, shared: bytes) -> bytes:
    cuts, sg, sr, _ = _parse(shared)
    m = _size(shared)
    codes = np.unique(codes_of(text))
    if len(sg) and len(codes):
        at = np.minimum(np.searchsorted(sg, codes), len(sg) - 1)
        hit = sg[at] == codes
        ranks = np.where(hit, sr[at], 1 << 40)
    else:
        ranks = np.full(len(codes), 1 << 40, dtype=np.int64)
    best = None
    for ti, c in enumerate(cuts):
        stopped_present = int(np.sum(ranks < c))
        n = len(codes) - stopped_present
        a = c - stopped_present
        for k in range(1, 5):
            fp = (1 - math.exp(-k * n / m)) ** k
            v = (1 - fp) * (1 - a / (a + PEN))
            if best is None or v > best[0]:
                best = (v, ti, k)
    _, ti, k = best
    sel = codes[ranks >= cuts[ti]]
    bits = np.zeros(m, dtype=bool)
    for constant in CONSTANTS[:k]:
        pos = ((sel * np.uint64(constant)) >> np.uint64(32)) % np.uint64(m)
        bits[pos.astype(np.int64)] = True
    return bytes([(ti << 4) | k]) + np.packbits(bits, bitorder="little").tobytes()


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if len(query) < N or not summary:
        return True
    cuts, _, _, rank = _parse(shared)
    m = _size(shared)
    ti = summary[0] >> 4
    k = summary[0] & 15
    cut = cuts[ti]
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        r = rank.get(code)
        if r is not None and r < cut:
            continue
        for constant in CONSTANTS[:k]:
            p = (((code * constant) % (1 << 64)) >> 32) % m
            if not (summary[1 + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END
