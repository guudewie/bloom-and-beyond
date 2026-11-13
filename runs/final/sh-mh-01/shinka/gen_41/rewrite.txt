# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
STEPH = 40
THRESHOLD = 0.97
C1 = 0x9E3779B97F4A7C15
M64 = (1 << 64) - 1
DICT_LOW = 0.12
DICT_CAP = 20000
# (n, hash constant, low, high, cap)
HSPEC = ((6, 0xD6E8FEB86659FD93, 0.04, 0.90, 4000),
         (8, 0xC2B2AE3D27D4EB4F, 0.03, 0.90, 7000))


def codes_n(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def hash_of(text: bytes, n: int, c: int) -> np.ndarray:
    x = codes_n(text, n)
    return ((x * np.uint64(c)) >> np.uint64(32)).astype(np.uint32)


def train(partitions) -> bytes:
    s4 = []
    sh = [[] for _ in HSPEC]
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            s4.append(np.unique(codes_n(text, 4)).astype(np.uint32))
        if i % STEPH == 0:
            for k, (n, c, _, _, _) in enumerate(HSPEC):
                sh[k].append(np.unique(hash_of(text, n, c)))
    grams, counts = np.unique(np.concatenate(s4), return_counts=True)
    s = len(s4)
    del s4
    stopm = counts >= math.ceil(THRESHOLD * s)
    dm = (~stopm) & (counts >= math.ceil(DICT_LOW * s))
    dg, dc = grams[dm], counts[dm]
    if len(dg) > DICT_CAP:
        dg = np.sort(dg[np.argsort(-dc, kind="stable")[:DICT_CAP]])
    stop = grams[stopm]
    hd = []
    for k, (n, c, lo, hi, cap) in enumerate(HSPEC):
        if not sh[k]:
            hd.append(np.zeros(0, np.uint32))
            continue
        h, hc = np.unique(np.concatenate(sh[k]), return_counts=True)
        m8 = len(sh[k])
        m = (hc >= max(2, math.ceil(lo * m8))) & (hc <= hi * m8)
        h, hc = h[m], hc[m]
        if len(h) > cap:
            h = np.sort(h[np.argsort(-hc, kind="stable")[:cap]])
        hd.append(h.astype(np.uint32))
        sh[k] = None
    head = np.array([len(stop), len(dg)] + [len(h) for h in hd], dtype="<u4")
    out = head.tobytes() + stop.astype("<u4").tobytes() + dg.astype("<u4").tobytes()
    for h in hd:
        out += h.astype("<u4").tobytes()
    return out


def _parse(shared):
    nh = len(HSPEC)
    if not shared:
        z = np.zeros(0, np.uint64)
        return z, z, [z] * nh
    hl = 4 * (2 + nh)
    lens = [int(x) for x in np.frombuffer(shared[:hl], dtype="<u4")]
    arr = np.frombuffer(shared[hl:], dtype="<u4").astype(np.uint64)
    out = []
    o = 0
    for L in lens:
        out.append(arr[o:o + L]); o += L
    return out[0], out[1], out[2:]


def _layout(shared, nd, hlens):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    offs = []
    o = (nd + 7) // 8
    for L in hlens:
        offs.append(o)
        o += (L + 7) // 8
    return offs, o, (total - o) * 8


def _member(arr, codes):
    if len(arr) == 0 or len(codes) == 0:
        return np.zeros(len(codes), bool), np.zeros(len(codes), np.int64)
    at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
    return arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, dg, hds = _parse(shared)
    offs, boff, size = _layout(shared, len(dg), [len(h) for h in hds])
    codes = np.unique(codes_n(text, 4))
    hit, _ = _member(stop, codes)
    codes = codes[~hit]
    parts = []
    bm = np.zeros(((len(dg) + 7) // 8) * 8, bool)
    hit, at = _member(dg, codes)
    bm[at[hit]] = True
    codes = codes[~hit]
    parts.append(np.packbits(bm, bitorder="little").tobytes())
    for (n, c, _, _, _), hd in zip(HSPEC, hds):
        b = np.zeros(((len(hd) + 7) // 8) * 8, bool)
        if len(hd):
            hs = np.unique(hash_of(text, n, c)).astype(np.uint64)
            hit, at = _member(hd, hs)
            b[at[hit]] = True
        parts.append(np.packbits(b, bitorder="little").tobytes())
    bits = np.zeros(size, bool)
    if len(codes):
        pos = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    parts.append(np.packbits(bits, bitorder="little").tobytes())
    return b"".join(parts)


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        stop, dg, hds = _parse(shared)
        offs, boff, size = _layout(shared, len(dg), [len(h) for h in hds])
        hmaps = [{c: i for i, c in enumerate(h.tolist())} for h in hds]
        _CACHE[shared] = (frozenset(stop.tolist()),
                          {c: i for i, c in enumerate(dg.tolist())},
                          hmaps, offs, boff, size)
    stop, dmap, hmaps, offs, boff, size = _CACHE[shared]
    L = len(query)
    for k in range(len(HSPEC) - 1, -1, -1):
        n, c = HSPEC[k][0], HSPEC[k][1]
        hm = hmaps[k]
        if not hm:
            continue
        off = offs[k]
        for i in range(L - n + 1):
            h = ((int.from_bytes(query[i:i + n], "little") * c) & M64) >> 32
            idx = hm.get(h)
            if idx is not None and not (summary[off + (idx >> 3)] >> (idx & 7)) & 1:
                return False
    for i in range(L - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        idx = dmap.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        p = (((code * C1) & M64) >> 32) % size
        if not (summary[boff + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END