# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 5
N = 4
W = 3
MINDF = 0.03
TOPTIER = 15
MIX = 0x9E3779B1
HCONST = 0xC2B2AE3D27D4EB4F


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def tier_of_frac(f):
    if f >= 0.9:
        return TOPTIER
    t = int(1 + 13 * (math.log(f / MINDF) / math.log(0.9 / MINDF)))
    return max(1, min(14, t))


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)) for i, t in enumerate(partitions) if i % STEP == 0]
    n = len(sampled)
    if n == 0:
        return b""
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    frac = counts / n
    keep = frac >= MINDF
    grams = grams[keep].astype(np.uint32)
    frac = frac[keep]
    tiers = np.array([tier_of_frac(f) for f in frac], dtype=np.uint8)
    return grams.astype("<u4").tobytes() + tiers.tobytes()


_CACHE = {}


def parse(shared):
    if shared in _CACHE:
        return _CACHE[shared]
    m = len(shared) // 5
    grams = np.frombuffer(shared[:4 * m], dtype="<u4").astype(np.uint64)
    tiers = np.frombuffer(shared[4 * m:], dtype=np.uint8).astype(np.uint64)
    d = dict(zip(grams.tolist(), tiers.tolist()))
    _CACHE[shared] = (grams, tiers, d)
    return _CACHE[shared]


def size_bits(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8


def bpos(code, size):
    return (((code * HCONST) % (1 << 64)) >> 32) % size


def build(text: bytes, shared: bytes) -> bytes:
    size = size_bits(shared)
    grams, tiers, _ = parse(shared)
    codes = codes_of(text)
    bits = np.zeros(size, dtype=bool)
    if len(codes) >= W:
        if len(grams):
            at = np.minimum(np.searchsorted(grams, codes), len(grams) - 1)
            t = np.where(grams[at] == codes, tiers[at], np.uint64(0))
        else:
            t = np.zeros(len(codes), dtype=np.uint64)
        perm = (codes * np.uint64(MIX)) & np.uint64(0xFFFFFFFF)
        keys = (t << np.uint64(32)) | perm
        m = len(keys) - W + 1
        mn = keys[:m].copy()
        for j in range(1, W):
            mn = np.minimum(mn, keys[j:j + m])
        mk = np.unique(mn)
        mk = mk[(mk >> np.uint64(32)) < np.uint64(TOPTIER)]
        # recover codes: invert perm via multiplicative inverse mod 2^32
        inv = pow(MIX, -1, 1 << 32)
        mc = ((mk & np.uint64(0xFFFFFFFF)) * np.uint64(inv)) & np.uint64(0xFFFFFFFF)
        pos = ((mc * np.uint64(HCONST)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if len(query) < N + W - 1:
        return True
    _, _, d = parse(shared)
    size = size_bits(shared)
    keys = []
    for i in range(len(query) - N + 1):
        c = int.from_bytes(query[i:i + N], "little")
        keys.append(((d.get(c, 0)) << 32) | ((c * MIX) & 0xFFFFFFFF))
    inv = pow(MIX, -1, 1 << 32)
    seen = set()
    for i in range(len(keys) - W + 1):
        k = min(keys[i:i + W])
        if k in seen:
            continue
        seen.add(k)
        if (k >> 32) >= TOPTIER:
            continue
        c = ((k & 0xFFFFFFFF) * inv) & 0xFFFFFFFF
        p = bpos(c, size)
        if not (summary[p >> 3] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END
