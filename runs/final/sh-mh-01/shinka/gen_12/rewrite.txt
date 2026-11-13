# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
THRESHOLD = 0.97
DICT_LOW = 0.2
DICT_CAP = 20000
C1 = 0x9E3779B97F4A7C15
C2 = 0xC2B2AE3D27D4EB4F
M64 = (1 << 64) - 1
FRAC8 = 0.35
FILL8 = 0.75  # target ratio items/bits


def codes_of(data, n):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return c


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t, 4)).astype(np.uint32)
               for i, t in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    s = len(sampled)
    stopm = counts >= math.ceil(THRESHOLD * s)
    dm = (~stopm) & (counts >= math.ceil(DICT_LOW * s))
    dg, dc = grams[dm], counts[dm]
    if len(dg) > DICT_CAP:
        order = np.argsort(-dc, kind="stable")[:DICT_CAP]
        dg = np.sort(dg[order])
    stop = grams[stopm]
    return (np.array([len(stop)], dtype="<u4").tobytes()
            + stop.astype("<u4").tobytes() + dg.astype("<u4").tobytes())


def _parse(shared):
    if not shared:
        return np.zeros(0, np.uint64), np.zeros(0, np.uint64)
    ns = int(np.frombuffer(shared[:4], dtype="<u4")[0])
    arr = np.frombuffer(shared[4:], dtype="<u4").astype(np.uint64)
    return arr[:ns], arr[ns:]


def _sizes(shared, ndict):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    bmb = (ndict + 7) // 8
    rest = total - bmb - 1
    b8 = int(rest * FRAC8)
    b4 = rest - b8
    return bmb, b4 * 8, b8 * 8


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0:
        return np.zeros(len(codes), bool)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes


def build(text: bytes, shared: bytes) -> bytes:
    stop, dg = _parse(shared)
    bmb, s4, s8 = _sizes(shared, len(dg))
    all4 = codes_of(text, 4)
    codes = np.unique(all4)
    codes = codes[~_member(stop, codes)]
    bm = np.zeros(bmb * 8, dtype=bool)
    if len(dg):
        at = np.minimum(np.searchsorted(dg, codes), len(dg) - 1)
        hit = dg[at] == codes
        bm[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(s4, dtype=bool)
    pos = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(s4)
    bits[pos.astype(np.int64)] = True
    # 8-grams with both halves common
    common = np.concatenate([stop, dg])
    common.sort()
    cm = _member(common, all4)
    T = 255
    bits8 = np.zeros(s8, dtype=bool)
    if len(all4) > 4:
        ok = cm[:-4] & cm[4:]
        c8 = np.unique(all4[:-4][ok] | (all4[4:][ok] << np.uint64(32)))
        h = c8 * np.uint64(C2)
        sel = (h >> np.uint64(56)).astype(np.int64)
        cap = int(s8 * FILL8)
        if len(c8) > cap:
            T = max(0, min(255, int(256 * cap / len(c8)) - 1))
        keep = sel <= T
        p8 = ((h[keep] >> np.uint64(16)) & np.uint64(0xFFFFFFFF)) % np.uint64(s8)
        bits8[p8.astype(np.int64)] = True
    return (np.packbits(bm, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes()
            + bytes([T])
            + np.packbits(bits8, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        stop, dg = _parse(shared)
        st = frozenset(stop.tolist())
        _CACHE[shared] = (st, {c: i for i, c in enumerate(dg.tolist())},
                          _sizes(shared, len(dg)))
    stop, dmap, (bmb, s4, s8) = _CACHE[shared]
    q = query
    L = len(q)
    if L < 4:
        return True
    off = bmb + s4 // 8
    for i in range(L - 3):
        code = int.from_bytes(q[i:i + 4], "little")
        if code in stop:
            continue
        idx = dmap.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        p = (((code * C1) & M64) >> 32) % s4
        if not (summary[bmb + (p >> 3)] >> (p & 7)) & 1:
            return False
    if L >= 8:
        T = summary[off]
        b8 = off + 1
        for i in range(L - 7):
            a = int.from_bytes(q[i:i + 4], "little")
            b = int.from_bytes(q[i + 4:i + 8], "little")
            if not ((a in stop or a in dmap) and (b in stop or b in dmap)):
                continue
            h = ((a | (b << 32)) * C2) & M64
            if (h >> 56) > T:
                continue
            p = ((h >> 16) & 0xFFFFFFFF) % s8
            if not (summary[b8 + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END