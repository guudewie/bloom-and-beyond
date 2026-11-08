# EVOLVE-BLOCK-START
import math
import zlib

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
STOP_T = 0.98
VMAX = 120000
VMIN_FRAC = 0.004
TRACK_CAP_FRAC = 0.5
HC = 0x9E3779B97F4A7C15
HC2 = 0xC2B2AE3D27D4EB4F
M64 = (1 << 64) - 1


# ---------------- gram extraction ----------------
def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - N + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


# ---------------- shared vocabulary codec ----------------
def _delta(a):
    if len(a) == 0:
        return b""
    a = a.astype(np.uint32)
    return np.diff(a, prepend=np.uint32(0)).astype("<u4").tobytes()


def _undelta(b):
    d = np.frombuffer(b, dtype="<u4").astype(np.uint64)
    return (np.cumsum(d) & np.uint64(0xFFFFFFFF)).astype(np.uint64)


def train(partitions) -> bytes:
    acc = []
    n = 0
    for i, t in enumerate(partitions):
        if i % STEP == 0:
            acc.append(np.unique(codes_of(t)))
            n += 1
    if n == 0:
        return b""
    grams, counts = np.unique(np.concatenate(acc), return_counts=True)
    frac = counts / n
    stop = np.sort(grams[frac >= STOP_T])
    cand = (frac < STOP_T) & (frac >= VMIN_FRAC)
    cg, cf = grams[cand], frac[cand]
    order = np.argsort(-cf, kind="stable")[:VMAX]
    tg = cg[order]
    tb = np.floor(np.log2(cf[order]) * 4).astype(np.int64)
    tracked = tg[np.lexsort((tg, -tb))]
    hdr = np.array([len(stop), len(tracked)], dtype="<u4").tobytes()
    return zlib.compress(hdr + _delta(stop) + _delta(tracked), 9)


class Vocab:
    def __init__(self, shared):
        if len(shared) < 8:
            self.stop = np.zeros(0, np.uint64)
            self.trs = np.zeros(0, np.uint64)
            self.trank = np.zeros(0, np.int64)
            self.sset = frozenset()
            self.tdict = {}
            return
        raw = zlib.decompress(shared)
        ns, nt = np.frombuffer(raw[:8], dtype="<u4").tolist()
        self.stop = _undelta(raw[8:8 + 4 * ns])
        tr = _undelta(raw[8 + 4 * ns:8 + 4 * ns + 4 * nt])
        srt = np.argsort(tr, kind="stable")
        self.trs = tr[srt]
        self.trank = srt.astype(np.int64)
        self.sset = frozenset(self.stop.tolist())
        self.tdict = {c: i for i, c in enumerate(tr.tolist())}


_VC = {}


def vocab(shared):
    v = _VC.get(shared)
    if v is None:
        v = Vocab(shared)
        _VC[shared] = v
    return v


def total_bytes(shared):
    return BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)


# ---------------- partition encoder ----------------
def _bloom(bcodes, bsize):
    nh = 1
    if len(bcodes) and bsize > 0:
        nh = max(1, min(6, int(round(math.log(2) * bsize / len(bcodes)))))
    bits = np.zeros(max(bsize, 0), dtype=bool)
    if len(bcodes) and bsize > 0:
        h1 = (bcodes * np.uint64(HC)) >> np.uint64(32)
        h2 = ((bcodes * np.uint64(HC2)) >> np.uint64(32)) | np.uint64(1)
        for j in range(nh):
            pos = (h1 + np.uint64(j) * h2) % np.uint64(bsize)
            bits[pos.astype(np.int64)] = True
    return nh, np.packbits(bits, bitorder="little").tobytes()


def build(text: bytes, shared: bytes) -> bytes:
    v = vocab(shared)
    nt = len(v.trs)
    tot = total_bytes(shared)
    codes = np.unique(codes_of(text))
    if len(v.stop) and len(codes):
        at = np.minimum(np.searchsorted(v.stop, codes), len(v.stop) - 1)
        codes = codes[v.stop[at] != codes]
    ranks = np.zeros(0, dtype=np.int64)
    rest = codes
    rcodes = np.zeros(0, dtype=np.uint64)
    if nt and len(codes):
        at = np.minimum(np.searchsorted(v.trs, codes), nt - 1)
        hit = v.trs[at] == codes
        ranks = v.trank[at[hit]]
        rest = codes[~hit]
        rcodes = codes[hit]
    full = np.zeros(max(nt, 1), dtype=bool)
    if len(ranks):
        full[ranks] = True
    cap = int(tot * TRACK_CAP_FRAC)

    def comp(k):
        if k == 0:
            return b""
        return zlib.compress(np.packbits(full[:k], bitorder="little").tobytes(), 9)

    k = nt
    blob = comp(k)
    if len(blob) > cap:
        lo, hi, best = 0, nt, b""
        while hi - lo > 256:
            mid = ((lo + hi) // 2) // 8 * 8
            if mid <= lo:
                break
            b = comp(mid)
            if len(b) <= cap:
                lo, best = mid, b
            else:
                hi = mid
        k, blob = lo, best
    extra = rcodes[ranks >= k] if len(ranks) else rcodes
    bcodes = np.concatenate([rest, extra]) if len(extra) else rest
    bsize = (tot - 7 - len(blob)) * 8
    nh, bbytes = _bloom(bcodes, bsize)
    hdr = (np.array([k], dtype="<u4").tobytes()
           + np.array([len(blob)], dtype="<u2").tobytes() + bytes([nh]))
    return hdr + blob + bbytes


# ---------------- query decoder ----------------
_SUM = {}


def decode(summary):
    r = _SUM.get(summary)
    if r is None:
        k = int.from_bytes(summary[0:4], "little")
        L = int.from_bytes(summary[4:6], "little")
        nh = summary[6]
        tb = zlib.decompress(summary[7:7 + L]) if L else b""
        boff = 7 + L
        r = (k, tb, boff, (len(summary) - boff) * 8, nh)
        _SUM[summary] = r
    return r


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if len(query) < N:
        return True
    v = vocab(shared)
    sset, tdict = v.sset, v.tdict
    k, tb, boff, bsize, nh = decode(summary)
    for i in range(len(query) - N + 1):
        c = int.from_bytes(query[i:i + N], "little")
        if c in sset:
            continue
        idx = tdict.get(c)
        if idx is not None and idx < k:
            if not (tb[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        if bsize <= 0:
            continue
        h1 = ((c * HC) & M64) >> 32
        h2 = (((c * HC2) & M64) >> 32) | 1
        for j in range(nh):
            p = (h1 + j * h2) % bsize
            if not (summary[boff + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END
