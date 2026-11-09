import math
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
# dictionary: gram length -> df threshold (exact per-partition bits for grams at/above it)
DICT = {4: 0.5, 6: 0.7, 10: 0.8}
BLOOM_N = (4,)
SAMPLE = 8
CHUNK = 40
BANDS = (0.0, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01)
MAXDF = 0.999
M64 = (1 << 64) - 1
P = 0x100000001B3
C1 = 0x9E3779B97F4A7C15
C2 = 0xBF58476D1CE4E5B9
C3 = 0x94D049BB133111EB


def hashes(data, n):
    b = np.frombuffer(data, dtype=np.uint8)
    w = len(b) - n + 1
    if w <= 0:
        return np.zeros(0, dtype=np.uint64)
    h = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        h = h * np.uint64(P) + b[j:j + w].astype(np.uint64)
    h ^= np.uint64(n * C1 & M64)
    h *= np.uint64(C2)
    h ^= h >> np.uint64(32)
    h *= np.uint64(C3)
    h ^= h >> np.uint64(29)
    return h


def hash1(g):
    h = 0
    for c in g:
        h = (h * P + c) & M64
    h ^= len(g) * C1 & M64
    h = (h * C2) & M64
    h ^= h >> 32
    h = (h * C3) & M64
    h ^= h >> 29
    return h


def train(partitions):
    acc = {n: (np.zeros(0, np.uint32), np.zeros(0, np.int64)) for n in DICT}
    chunk = {n: [] for n in DICT}
    total = 0

    def flush():
        for n in DICT:
            if not chunk[n]:
                continue
            k, c = np.unique(np.concatenate(chunk[n]), return_counts=True)
            keep = c >= max(2, int(0.6 * DICT[n] * CHUNK))
            k, c = k[keep], c[keep]
            ak, ac = acc[n]
            allk = np.concatenate([ak, k]); allc = np.concatenate([ac, c])
            u, inv = np.unique(allk, return_inverse=True)
            s = np.zeros(len(u), np.int64); np.add.at(s, inv, allc)
            acc[n] = (u, s)
            chunk[n] = []

    for i, text in enumerate(partitions):
        if i % SAMPLE:
            continue
        total += 1
        for n in DICT:
            chunk[n].append(np.unique((hashes(text, n) >> np.uint64(32)).astype(np.uint32)))
        if total % CHUNK == 0:
            flush()
    flush()
    bands = [[] for _ in range(len(BANDS) - 1)]
    for n, th in DICT.items():
        k, c = acc[n]
        df = c / total
        keep = (df >= th) & (df < MAXDF)
        k, df = k[keep], df[keep]
        bi = np.searchsorted(BANDS, df, side='right') - 1
        for b in range(len(bands)):
            bands[b].append(k[bi == b])
    out = [np.array([len(BANDS) - 1], '<u4')]
    arrs = []
    for b in range(len(bands)):
        a = np.unique(np.concatenate(bands[b])).astype('<u4')
        arrs.append(a)
    out.append(np.array([len(a) for a in arrs], '<u4'))
    out.extend(arrs)
    return b''.join(x.tobytes() for x in out)


def parse_shared(shared):
    nb = int(np.frombuffer(shared, '<u4', 1)[0])
    sizes = np.frombuffer(shared, '<u4', nb, 4)
    keys = np.frombuffer(shared, '<u4', int(sizes.sum()), 4 + 4 * nb)
    return sizes.astype(np.int64), keys


class BitW:
    def __init__(self):
        self.parts = []

    def add(self, bits):
        self.parts.append(np.asarray(bits, dtype=np.uint8))

    def num(self, v, w):
        self.add((v >> np.arange(w)) & 1)

    def bytes(self):
        a = np.concatenate(self.parts) if self.parts else np.zeros(0, np.uint8)
        return np.packbits(a, bitorder='little').tobytes(), len(a)


def ef_cost(n, U):
    if n == 0:
        return 0
    l = max(0, int(math.floor(math.log2(U / n))))
    return n * l + n + (U >> l) + 1


def ef_write(w, x, U):
    n = len(x)
    if n == 0:
        return
    l = max(0, int(math.floor(math.log2(U / n))))
    if l:
        lo = (x & ((1 << l) - 1)).astype(np.int64)
        w.add(((lo[:, None] >> np.arange(l)) & 1).ravel())
    hi = (x >> l) + np.arange(n)
    hb = np.zeros(n + (U >> l) + 1, np.uint8); hb[hi] = 1
    w.add(hb)


def ef_read(bits, pos, n, U):
    l = max(0, int(math.floor(math.log2(U / n))))
    if l:
        lo = bits[pos:pos + n * l].reshape(n, l).astype(np.int64) @ (1 << np.arange(l))
        pos += n * l
    else:
        lo = 0
    hl = n + (U >> l) + 1
    hi = np.flatnonzero(bits[pos:pos + hl])[:n] - np.arange(n)
    return (hi << l) + lo, pos + hl


def width(U):
    return max(1, int(U).bit_length())


def build(text, shared):
    budget = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    sizes, keys = parse_shared(shared)
    order = np.argsort(keys, kind='stable')
    skeys = keys[order]
    present = np.zeros(len(keys), np.uint8)
    rest = []
    for n in sorted(set(DICT) | set(BLOOM_N)):
        h = np.unique(hashes(text, n))
        k32 = (h >> np.uint64(32)).astype(np.uint32)
        if n in DICT and len(skeys):
            at = np.minimum(np.searchsorted(skeys, k32), len(skeys) - 1)
            hit = skeys[at] == k32
            present[order[at[hit]]] = 1
        else:
            hit = np.zeros(len(h), bool)
        if n in BLOOM_N:
            rest.append(h[~hit])
    w = BitW()
    start = 0
    for U in sizes:
        U = int(U)
        seg = present[start:start + U]; start += U
        if U == 0:
            continue
        ones = np.flatnonzero(seg)
        n1 = len(ones)
        c_raw = U
        c1 = ef_cost(n1, U) + width(U)
        c0 = ef_cost(U - n1, U) + width(U)
        best = min(c_raw, c1, c0)
        if best == c_raw:
            w.num(0, 2); w.add(seg)
        elif best == c1:
            w.num(1, 2); w.num(n1, width(U)); ef_write(w, ones, U)
        else:
            w.num(2, 2); w.num(U - n1, width(U)); ef_write(w, np.flatnonzero(seg == 0), U)
    dbytes, _ = w.bytes()
    head = len(dbytes).to_bytes(2, 'little')
    m = (budget - 2 - len(dbytes)) * 8
    bits = np.zeros(m, np.uint8)
    if rest:
        h = np.concatenate(rest)
        bits[((h & np.uint64(0xFFFFFFFF)) % np.uint64(m)).astype(np.int64)] = 1
    return head + dbytes + np.packbits(bits, bitorder='little').tobytes()


_SH = {}
_DEC = {}
_Q = {}


def _shared_info(shared):
    info = _SH.get(shared)
    if info is None:
        sizes, keys = parse_shared(shared)
        info = (sizes, {int(k): i for i, k in enumerate(keys.tolist())})
        _SH[shared] = info
    return info


def _decode(summary, sizes):
    d = _DEC.get(summary)
    if d is not None:
        return d
    L = int.from_bytes(summary[:2], 'little')
    bits = np.unpackbits(np.frombuffer(summary, np.uint8, L, 2), bitorder='little')
    pos = 0
    out = []
    for U in sizes:
        U = int(U)
        if U == 0:
            continue
        mode = int(bits[pos]) | int(bits[pos + 1]) << 1; pos += 2
        if mode == 0:
            out.append(bits[pos:pos + U]); pos += U
        else:
            wd = width(U)
            n = int(bits[pos:pos + wd].astype(np.int64) @ (1 << np.arange(wd))); pos += wd
            seg = np.zeros(U, np.uint8) if mode == 1 else np.ones(U, np.uint8)
            if n:
                x, pos = ef_read(bits, pos, n, U)
                seg[x] = 1 if mode == 1 else 0
            out.append(seg)
    allb = np.concatenate(out) if out else np.zeros(0, np.uint8)
    d = (np.packbits(allb, bitorder='little').tobytes(), 2 + L, (len(summary) - 2 - L) * 8)
    _DEC[summary] = d
    return d


def _query(query, kmap):
    r = _Q.get(query)
    if r is not None:
        return r
    di = []
    bh = []
    lens = sorted(set(DICT) | set(BLOOM_N))
    for n in lens:
        for i in range(len(query) - n + 1):
            h = hash1(query[i:i + n])
            idx = kmap.get(h >> 32) if n in DICT else None
            if idx is not None:
                di.append(idx)
            elif n in BLOOM_N:
                bh.append(h & 0xFFFFFFFF)
    r = (tuple(sorted(set(di))), tuple(sorted(set(bh))))
    _Q[query] = r
    return r


def may_contain(summary, query, shared):
    sizes, kmap = _shared_info(shared)
    di, bh = _query(query, kmap)
    if not di and not bh:
        return True
    D, off, m = _decode(summary, sizes)
    for i in di:
        if not (D[i >> 3] >> (i & 7)) & 1:
            return False
    for h in bh:
        p = h % m
        if not (summary[off + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
