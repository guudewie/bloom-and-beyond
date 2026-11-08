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
CAP_FRACS = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75)
HC = 0x9E3779B97F4A7C15
HC2 = 0xC2B2AE3D27D4EB4F
M64 = (1 << 64) - 1
HDR = 7


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - N + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _delta(a):
    if len(a) == 0:
        return b""
    a = a.astype(np.uint32)
    return np.diff(a, prepend=np.uint32(0)).astype("<u4").tobytes()


def _undelta(b):
    d = np.frombuffer(b, dtype="<u4").astype(np.uint64)
    return (np.cumsum(d) & np.uint64(0xFFFFFFFF)).astype(np.uint64)


def train(partitions) -> bytes:
    acc, n = [], 0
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
    o2 = np.lexsort((tg, -tb))
    tracked = tg[o2]
    tbs = tb[o2]
    # bucket runs: (bucket value, count)
    vals, idx, cnts = np.unique(-tbs, return_index=True, return_counts=True)
    runs = np.stack([(-vals).astype(np.int32), cnts.astype(np.int32)], 1).astype("<i4").tobytes()
    hdr = np.array([len(stop), len(tracked), len(vals)], dtype="<u4").tobytes()
    return zlib.compress(hdr + _delta(stop) + _delta(tracked) + runs, 9)


class Shared:
    def __init__(self, shared):
        self.total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
        if len(shared) < 8:
            self.stop = np.zeros(0, np.uint64)
            self.trs = np.zeros(0, np.uint64)
            self.trank = np.zeros(0, np.int64)
            self.w = np.zeros(0)
            self.sset, self.tdict = frozenset(), {}
            return
        raw = zlib.decompress(shared)
        ns, nt, nb = np.frombuffer(raw[:12], dtype="<u4").tolist()
        o = 12
        self.stop = _undelta(raw[o:o + 4 * ns]); o += 4 * ns
        tr = _undelta(raw[o:o + 4 * nt]); o += 4 * nt
        runs = np.frombuffer(raw[o:o + 8 * nb], dtype="<i4").reshape(-1, 2)
        if nb:
            self.w = np.repeat(np.power(2.0, runs[:, 0] / 4.0), runs[:, 1])[:nt]
        else:
            self.w = np.ones(nt)
        srt = np.argsort(tr, kind="stable")
        self.trs = tr[srt]
        self.trank = srt.astype(np.int64)
        self.sset = frozenset(self.stop.tolist())
        self.tdict = {c: i for i, c in enumerate(tr.tolist())}


_SH = {}


def get_shared(shared):
    s = _SH.get(shared)
    if s is None:
        s = _SH[shared] = Shared(shared)
    return s


def _member(arr, codes):
    if len(arr) == 0 or len(codes) == 0:
        return np.zeros(len(codes), bool), np.zeros(len(codes), np.int64)
    at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
    return arr[at] == codes, at


def _tier1(full, nt, cap):
    def comp(k):
        return b"" if k == 0 else zlib.compress(
            np.packbits(full[:k], bitorder="little").tobytes(), 9)
    blob = comp(nt)
    if len(blob) <= cap:
        return nt, blob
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
    return lo, best


def _nh(n, bsize):
    if n and bsize > 0:
        return max(1, min(6, int(round(math.log(2) * bsize / n))))
    return 1


def _tier2(codes, nbytes):
    bsize = max(nbytes, 0) * 8
    nh = _nh(len(codes), bsize)
    bits = np.zeros(bsize, dtype=bool)
    if len(codes) and bsize > 0:
        h1 = (codes * np.uint64(HC)) >> np.uint64(32)
        h2 = ((codes * np.uint64(HC2)) >> np.uint64(32)) | np.uint64(1)
        for j in range(nh):
            pos = (h1 + np.uint64(j) * h2) % np.uint64(bsize)
            bits[pos.astype(np.int64)] = True
    return nh, np.packbits(bits, bitorder="little").tobytes()


def build(text: bytes, shared: bytes = b"") -> bytes:
    S = get_shared(shared)
    nt = len(S.trs)
    codes = np.unique(codes_of(text))
    st, _ = _member(S.stop, codes)
    codes = codes[~st]
    hit, at = _member(S.trs, codes)
    ranks = S.trank[at[hit]] if hit.any() else np.zeros(0, np.int64)
    rcodes, rest = codes[hit], codes[~hit]
    full = np.zeros(max(nt, 1), dtype=bool)
    if len(ranks):
        full[ranks] = True
    absw = np.where(full[:nt], 0.0, S.w) if nt else np.zeros(0)
    cabs = np.concatenate([[0.0], np.cumsum(absw)])
    tot_abs = cabs[-1]
    untracked_mass = tot_abs + 1.0
    best = None
    seen = set()
    for f in CAP_FRACS:
        k, blob = _tier1(full, nt, int(S.total * f))
        if k in seen:
            continue
        seen.add(k)
        nb = int((ranks >= k).sum()) if len(ranks) else 0
        n2 = len(rest) + nb
        bsize = max(S.total - HDR - len(blob), 0) * 8
        nh = _nh(n2, bsize)
        if bsize > 0:
            fill = 1.0 - math.exp(-nh * n2 / bsize)
            rej = 1.0 - fill ** nh
        else:
            rej = 0.0
        val = cabs[k] + rej * (tot_abs - cabs[k] + untracked_mass)
        if best is None or val > best[0]:
            best = (val, k, blob)
    _, k, blob = best
    extra = rcodes[ranks >= k] if len(ranks) else rcodes
    bcodes = np.concatenate([rest, extra]) if len(extra) else rest
    nh, bloom = _tier2(bcodes, S.total - HDR - len(blob))
    hdr = int(k).to_bytes(4, "little") + len(blob).to_bytes(2, "little") + bytes([nh])
    return hdr + blob + bloom


class Decoded:
    __slots__ = ("k", "tb", "boff", "bsize", "nh", "s")

    def __init__(self, s):
        self.s = s
        self.k = int.from_bytes(s[0:4], "little")
        L = int.from_bytes(s[4:6], "little")
        self.nh = s[6]
        self.tb = zlib.decompress(s[HDR:HDR + L]) if L else b""
        self.boff = HDR + L
        self.bsize = (len(s) - self.boff) * 8

    def absent(self, c, tdict):
        idx = tdict.get(c)
        if idx is not None and idx < self.k:
            return not (self.tb[idx >> 3] >> (idx & 7)) & 1
        bs = self.bsize
        if bs <= 0:
            return False
        h1 = ((c * HC) & M64) >> 32
        h2 = (((c * HC2) & M64) >> 32) | 1
        s, bo = self.s, self.boff
        for j in range(self.nh):
            p = (h1 + j * h2) % bs
            if not (s[bo + (p >> 3)] >> (p & 7)) & 1:
                return True
        return False


_SUM = {}


def may_contain(summary: bytes, query: bytes, shared: bytes = b"") -> bool:
    if len(query) < N:
        return True
    S = get_shared(shared)
    d = _SUM.get(summary)
    if d is None:
        d = _SUM[summary] = Decoded(summary)
    sset, tdict = S.sset, S.tdict
    for i in range(len(query) - N + 1):
        c = int.from_bytes(query[i:i + N], "little")
        if c in sset:
            continue
        if d.absent(c, tdict):
            return False
    return True
# EVOLVE-BLOCK-END