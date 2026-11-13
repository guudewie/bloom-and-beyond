# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
CONST = 0x9E3779B97F4A7C15
# (n, sampling step, stop threshold, dictionary size)
TIERS = ((4, 10, 0.95, 16000), (6, 60, 0.90, 6000), (8, 60, 0.90, 8000))


def codes_of(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    samples = [[] for _ in TIERS]
    for i, text in enumerate(partitions):
        for t, (n, step, _, _) in enumerate(TIERS):
            if i % step == 0:
                u = np.unique(codes_of(text, n))
                samples[t].append(u.astype(np.uint32) if n == 4 else u)
    out = []
    stop = np.zeros(0, dtype=np.uint64)
    dicts = []
    for t, (n, step, thr, size) in enumerate(TIERS):
        ns = max(1, len(samples[t]))
        g, c = np.unique(np.concatenate(samples[t]) if samples[t] else np.zeros(0, np.uint64),
                         return_counts=True)
        samples[t] = None
        th = math.ceil(thr * ns)
        if n == 4:
            stop = np.sort(g[c >= th]).astype(np.uint64)
            keep = c < th
        else:
            keep = (c < th) & (c >= 2)
        g, c = g[keep], c[keep]
        d = np.sort(g[np.argsort(-c, kind="stable")[:size]]).astype(np.uint64)
        dicts.append(d)
    head = np.array([len(stop)] + [len(d) for d in dicts], dtype="<u4")
    out = [head.tobytes(), stop.astype("<u4").tobytes()]
    for d in dicts:
        out.append(d.astype("<u8").tobytes())
    return b"".join(out)


def _parse(shared):
    k = len(TIERS)
    head = np.frombuffer(shared[:4 * (k + 1)], dtype="<u4")
    o = 4 * (k + 1)
    ns = int(head[0])
    stop = np.frombuffer(shared[o:o + 4 * ns], dtype="<u4").astype(np.uint64)
    o += 4 * ns
    dicts = []
    for t in range(k):
        m = int(head[t + 1])
        dicts.append(np.frombuffer(shared[o:o + 8 * m], dtype="<u8").astype(np.uint64))
        o += 8 * m
    return stop, dicts


def _layout(shared, dicts):
    offs = []
    o = 0
    for d in dicts:
        offs.append(o)
        o += (len(d) + 7) // 8
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - o) * 8
    return offs, o, size


def _bits(arr, codes):
    nb = (len(arr) + 7) // 8
    bits = np.zeros(nb * 8, dtype=bool)
    hit = np.zeros(len(codes), dtype=bool)
    if len(arr) and len(codes):
        at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
        hit = arr[at] == codes
        bits[at[hit]] = True
    return np.packbits(bits, bitorder="little").tobytes(), hit


def build(text: bytes, shared: bytes) -> bytes:
    stop, dicts = _parse(shared)
    offs, base, size = _layout(shared, dicts)
    parts = []
    rest = None
    for t, (n, _, _, _) in enumerate(TIERS):
        codes = np.unique(codes_of(text, n))
        if n == 4 and len(stop) and len(codes):
            at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
            codes = codes[stop[at] != codes]
        p, hit = _bits(dicts[t], codes)
        parts.append(p)
        if n == 4:
            rest = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    if rest is not None and len(rest):
        pos = ((rest * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return b"".join(parts) + np.packbits(bits, bitorder="little").tobytes()


_C = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _C:
        stop, dicts = _parse(shared)
        offs, base, size = _layout(shared, dicts)
        maps = [{c: i for i, c in enumerate(d.tolist())} for d in dicts]
        _C[shared] = (frozenset(stop.tolist()), maps, offs, base, size)
    stop, maps, offs, base, size = _C[shared]
    L = len(query)
    for t in (2, 1):
        n = TIERS[t][0]
        mp, off = maps[t], offs[t]
        for i in range(L - n + 1):
            j = mp.get(int.from_bytes(query[i:i + n], "little"))
            if j is not None and not (summary[off + (j >> 3)] >> (j & 7)) & 1:
                return False
    mp, off = maps[0], offs[0]
    for i in range(L - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        j = mp.get(code)
        if j is not None:
            if not (summary[off + (j >> 3)] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * CONST) % (1 << 64)) >> 32) % size
        if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END