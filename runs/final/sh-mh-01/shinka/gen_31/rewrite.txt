# EVOLVE-BLOCK-START
import math
import struct

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP4 = 10
STEPX = 20
STOP_FRAC = 0.99
M4 = 20000
TABLES = ((8, 4000), (6, 3000))  # longer n first
HI = 0.8
MUL = 0x9E3779B97F4A7C15


def codes_n(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _merge(G, C, g, c):
    ag = np.concatenate([G, g])
    ac = np.concatenate([C, c])
    o = np.argsort(ag, kind="stable")
    ag, ac = ag[o], ac[o]
    if len(ag) == 0:
        return ag, ac
    starts = np.flatnonzero(np.concatenate([[True], ag[1:] != ag[:-1]]))
    return ag[starts], np.add.reduceat(ac, starts)


class _Counter:
    def __init__(self, n):
        self.n = n
        self.G = np.zeros(0, dtype=np.uint64)
        self.C = np.zeros(0, dtype=np.int64)
        self.batch = []
        self.docs = 0

    def add(self, t):
        self.batch.append(np.unique(codes_n(t, self.n)))
        self.docs += 1
        if len(self.batch) >= 20:
            self.flush()
            if len(self.G) > 12_000_000:
                k = self.C >= 2
                self.G, self.C = self.G[k], self.C[k]

    def flush(self):
        if self.batch:
            g, c = np.unique(np.concatenate(self.batch), return_counts=True)
            self.G, self.C = _merge(self.G, self.C, g, c.astype(np.int64))
            self.batch = []

    def top(self, m):
        self.flush()
        k = self.C < HI * max(self.docs, 1)
        G, C = self.G[k], self.C[k]
        return np.sort(G[np.argsort(-C, kind="stable")[:m]])


def train(partitions) -> bytes:
    s4 = []
    counters = [_Counter(n) for n, _ in TABLES]
    for i, t in enumerate(partitions):
        if i % STEP4 == 0:
            s4.append(np.unique(codes_n(t, 4)))
        if i % STEPX == 0:
            for c in counters:
                c.add(t)
    grams, counts = np.unique(np.concatenate(s4), return_counts=True)
    thr = math.ceil(STOP_FRAC * len(s4))
    stop = np.sort(grams[counts >= thr])
    rest = counts < thr
    g2, c2 = grams[rest], counts[rest]
    exact = np.sort(g2[np.argsort(-c2, kind="stable")[:M4]])
    out = [struct.pack("<III", len(stop), len(exact), len(TABLES)),
           stop.astype("<u4").tobytes(), exact.astype("<u4").tobytes()]
    for (n, m), c in zip(TABLES, counters):
        arr = c.top(m)
        out.append(struct.pack("<II", n, len(arr)))
        out.append(arr.astype("<u8").tobytes())
    return b"".join(out)


def _parse(shared):
    ns, ne, nt = struct.unpack_from("<III", shared, 0)
    off = 12
    stop = np.frombuffer(shared, dtype="<u4", count=ns, offset=off).astype(np.uint64)
    off += 4 * ns
    exact = np.frombuffer(shared, dtype="<u4", count=ne, offset=off).astype(np.uint64)
    off += 4 * ne
    tabs = []
    for _ in range(nt):
        n, cnt = struct.unpack_from("<II", shared, off)
        off += 8
        arr = np.frombuffer(shared, dtype="<u8", count=cnt, offset=off).astype(np.uint64)
        off += 8 * cnt
        tabs.append((n, arr))
    return stop, exact, tabs


def _layout(shared, ne, tabs):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    eb = (ne + 7) // 8
    offs = []
    off = eb
    for _, arr in tabs:
        offs.append(off)
        off += (len(arr) + 7) // 8
    return eb, offs, off, (total - off) * 8


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0 or len(codes) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def _bits(nbits, idx):
    b = np.zeros(((nbits + 7) // 8) * 8, dtype=bool)
    b[idx] = True
    return np.packbits(b, bitorder="little").tobytes()


def build(text: bytes, shared: bytes) -> bytes:
    stop, exact, tabs = _parse(shared)
    eb, offs, base, bsize = _layout(shared, len(exact), tabs)
    codes = np.unique(codes_n(text, 4))
    ins, _ = _member(stop, codes)
    codes = codes[~ins]
    ine, at = _member(exact, codes)
    parts = [_bits(len(exact), at[ine])]
    for n, arr in tabs:
        cn = np.unique(codes_n(text, n))
        inn, atn = _member(arr, cn)
        parts.append(_bits(len(arr), atn[inn]))
    rest = codes[~ine]
    bbits = np.zeros(bsize, dtype=bool)
    if bsize > 0 and len(rest):
        pos = ((rest * np.uint64(MUL)) >> np.uint64(32)) % np.uint64(bsize)
        bbits[pos.astype(np.int64)] = True
    parts.append(np.packbits(bbits, bitorder="little").tobytes())
    return b"".join(parts)


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, exact, tabs = _parse(shared)
        eb, offs, base, bsize = _layout(shared, len(exact), tabs)
        tl = [(n, {g: i for i, g in enumerate(arr.tolist())}, o)
              for (n, arr), o in zip(tabs, offs)]
        c = (frozenset(stop.tolist()), {g: i for i, g in enumerate(exact.tolist())},
             tl, base, bsize)
        _CACHE[shared] = c
    stop, idx, tl, base, bsize = c
    L = len(query)
    for n, d, o in tl:
        for i in range(L - n + 1):
            j = d.get(int.from_bytes(query[i:i + n], "little"))
            if j is not None and not (summary[o + (j >> 3)] >> (j & 7)) & 1:
                return False
    M64 = (1 << 64) - 1
    for i in range(L - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        j = idx.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
        elif bsize > 0:
            p = (((code * MUL) & M64) >> 32) % bsize
            if not (summary[base + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END