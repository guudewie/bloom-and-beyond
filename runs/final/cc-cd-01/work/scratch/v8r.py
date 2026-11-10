import math
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 20
KEEP = 400
LEVELS = (4, 5, 6, 8, 10, 12, 16)
DLO = (0.3, 0.35, 0.35, 0.3, 0.25, 0.25, 0.25)
STOP = 0.97
MINCOUNT = 0.1
BLOOM_NS = (4,)
THETA = 0.01        # ribbon grams with df below this are 'rare' and fill the planes first
RHO = 0.3           # share of the plane order given to rare grams
F_BITS_PER = 6
CACHE_TAG = repr(THETA)
EDGES = (0.04, 0.12, 0.25, 0.4, 0.6, 0.75, 0.88, 0.96)
C1, C2, C3 = 0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9
M64 = (1 << 64) - 1


def keys2d(win: np.ndarray) -> np.ndarray:
    """64-bit key of every row of a (count, n) uint8 array."""
    cnt, n = win.shape
    a = np.zeros(cnt, dtype=np.uint64)
    for j in range(min(n, 8)):
        a |= win[:, j].astype(np.uint64) << np.uint64(8 * j)
    k = a * np.uint64(C1)
    if n > 8:
        b = np.zeros(cnt, dtype=np.uint64)
        for j in range(8, n):
            b |= win[:, j].astype(np.uint64) << np.uint64(8 * (j - 8))
        k ^= b * np.uint64(C2)
    k ^= np.uint64((n * C3) & M64)
    k ^= k >> np.uint64(29)
    k *= np.uint64(C2)
    k ^= k >> np.uint64(32)
    return k


def windows(data, n):
    buf = np.frombuffer(data, dtype=np.uint8)
    if len(buf) < n:
        return np.zeros((0, n), dtype=np.uint8)
    return np.lib.stride_tricks.sliding_window_view(buf, n)


def keys_of(data, n):
    return keys2d(windows(data, n))


def train(partitions) -> bytes:
    return finish(*count(partitions))


def count(partitions):
    acc = {n: [] for n in LEVELS}
    kept = []
    cnt = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        cnt += 1
        for n in LEVELS:
            acc[n].append(np.unique(keys_of(text, n)))
        kept.append(text)
        if len(kept) > KEEP:
            kept.pop(0)
    stats = {}
    for n in LEVELS:
        g, c = np.unique(np.concatenate(acc[n]), return_counts=True)
        acc[n] = None
        keep = c >= (min(THETA, MINCOUNT) if n in BLOOM_NS else MINCOUNT) * cnt
        stats[n] = (g[keep], c[keep])
    return cnt, stats, kept


def finish(cnt, stats, kept):
    stop_parts, out, freq_parts = [], [], []
    for li, n in enumerate(LEVELS):
        g, c = stats[n]
        df = c / cnt
        stop_parts.append(g[df >= STOP])
        if n in BLOOM_NS:
            freq_parts.append(g[(df >= THETA) & (df < min(DLO[li], STOP))])
        want = g[(df >= DLO[li]) & (df < STOP)]
        found = {}
        for text in kept:
            w = windows(text, n)
            k = keys2d(w)
            hit = np.isin(k, want)
            idx = np.flatnonzero(hit)
            kk = k[idx]
            kk, first = np.unique(kk, return_index=True)
            for key, j in zip(kk.tolist(), idx[first].tolist()):
                if key not in found:
                    found[key] = w[j].tobytes()
            if len(found) == len(want):
                break
        grams = sorted(found.values())
        out.append(np.frombuffer(b"".join(grams), dtype=np.uint8).reshape(-1, n) if grams else np.zeros((0, n), np.uint8))
    stop = np.sort(np.concatenate(stop_parts)).astype("<u8")
    head = np.array([len(stop)] + [len(o) for o in out], dtype="<u4").tobytes()
    base = head + stop.tobytes() + b"".join(o.tobytes() for o in out)
    S = Shared(base + bytes(sum(len(o) for o in out)))
    S.F = np.zeros(0, dtype=bool)
    el = np.zeros(S.total)
    pr = np.zeros(S.total)
    for text in kept:
        present = present_of(text, S)
        for li in range(len(LEVELS)):
            sl = slice(S.base[li], S.base[li] + S.counts[li])
            e = S.eligible(li, present)
            el[sl] += e
            pr[sl] += e & present[sl]
    p = (pr + 0.3) / (el + 0.6)
    buckets = np.searchsorted(np.array(EDGES), p).astype(np.uint8)
    freq = np.concatenate(freq_parts) if freq_parts else np.zeros(0, np.uint64)
    fb = max(64, int(len(freq) * F_BITS_PER)) // 8 * 8
    F = np.zeros(fb, dtype=bool)
    for j in (1, 2):
        F[fpos(freq, j, fb)] = True
    return base + buckets.tobytes() + np.packbits(F, bitorder="little").tobytes()


FSALT = (0, 0xD6E8FEB86659FD93, 0xA0761D6478BD642F)


def fpos(keys, j, size):
    return (((keys * np.uint64(FSALT[j])) >> np.uint64(20)) % np.uint64(size)).astype(np.int64)


def plane_order(keys, S):
    """position of each ribbon key in the plane order, 0..65535: rare grams first."""
    u = (mixv(keys, USALT) >> np.uint64(48)).astype(np.int64)
    if len(S.F) == 0:
        return u
    rare = np.zeros(len(keys), dtype=bool)
    for j in (1, 2):
        rare |= ~S.F[fpos(keys, j, len(S.F))]
    cut = int(RHO * 65536)
    return np.where(~rare, (u * cut) >> 16, cut + ((u * (65536 - cut)) >> 16))


class Shared:
    def __init__(self, shared):
        L = len(LEVELS)
        head = np.frombuffer(shared[:4 * (L + 1)], dtype="<u4")
        ns = int(head[0])
        pos = 4 * (L + 1)
        self.stop = np.frombuffer(shared[pos:pos + 8 * ns], dtype="<u8")
        self.stopset = frozenset(self.stop.tolist())
        pos += 8 * ns
        self.keys = []      # per level: sorted keys
        self.order = []     # per level: argsort
        self.base = []      # per level: global index offset
        self.subs = []      # per level: list of arrays of global indices (-1 if not in dict)
        self.kmap = {}      # key -> global index
        tot = 0
        for li, n in enumerate(LEVELS):
            c = int(head[li + 1])
            grams = np.frombuffer(shared[pos:pos + c * n], dtype=np.uint8).reshape(c, n)
            pos += c * n
            k = keys2d(grams)
            o = np.argsort(k)
            self.keys.append(k[o])
            self.order.append(o)
            self.base.append(tot)
            for i, key in enumerate(k.tolist()):
                self.kmap[key] = tot + i
            subs = []
            for lj in range(li):
                m = LEVELS[lj]
                for off in range(n - m + 1):
                    sk = keys2d(np.ascontiguousarray(grams[:, off:off + m]))
                    subs.append(self.lookup(lj, sk))
            self.subs.append(subs)
            tot += c
        self.total = tot
        self.bucket = np.frombuffer(shared[pos:pos + tot], dtype=np.uint8)
        self.F = np.unpackbits(np.frombuffer(shared[pos + tot:], dtype=np.uint8), bitorder="little").astype(bool)
        self.counts = [len(k) for k in self.keys]
        self.budget = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)

    def lookup(self, li, k):
        """global dict index of each key at level li, -1 if absent."""
        ks = self.keys[li]
        if len(ks) == 0:
            return np.full(len(k), -1, dtype=np.int64)
        at = np.minimum(np.searchsorted(ks, k), len(ks) - 1)
        return np.where(ks[at] == k, self.order[li][at] + self.base[li], -1)

    def eligible(self, li, present):
        if li == 0:
            return np.ones(self.counts[0], dtype=bool)
        e = np.ones(self.counts[li], dtype=bool)
        for s in self.subs[li]:
            e &= (s < 0) | present[np.maximum(s, 0)]
        return e


_SH = [None, None]


def get_shared(shared):
    if _SH[0] is not shared:
        if _SH[0] is None or _SH[0] != shared:
            _SH[1] = Shared(shared)
        _SH[0] = shared
    return _SH[1]


def bits_of_int(v, width):
    return ((v >> np.arange(width)) & 1).astype(bool)


def ef_encode(posns, E):
    """Elias-Fano of sorted positions in [0,E) -> bool array; header has k (16 bits)."""
    k = len(posns)
    l = max(0, int(math.floor(math.log2(E / k)))) if k else 0
    out = [bits_of_int(k, 16)]
    if k:
        p = np.asarray(posns, dtype=np.int64)
        low = (p[:, None] >> np.arange(l)) & 1 if l else np.zeros((k, 0), np.int64)
        out.append(low.astype(bool).ravel())
        high = p >> l
        hb = np.zeros(int(high[-1]) + k, dtype=bool)
        hb[high + np.arange(k)] = True
        out.append(hb)
    return np.concatenate(out)


def present_of(text, S, want_bloom=False):
    present = np.zeros(S.total, dtype=bool)
    bloomkeys = []
    for li, n in enumerate(LEVELS):
        k = np.unique(keys_of(text, n))
        g = S.lookup(li, k)
        present[g[g >= 0]] = True
        if want_bloom and n in BLOOM_NS:
            rest = k[g < 0]
            if len(S.stop):
                at = np.minimum(np.searchsorted(S.stop, rest), len(S.stop) - 1)
                rest = rest[S.stop[at] != rest]
            bloomkeys.append(rest)
    if want_bloom:
        bloomkeys = np.concatenate(bloomkeys)
    return (present, bloomkeys) if want_bloom else present


def groups(S, li, e):
    """eligible global indices of level li, split by probability bucket."""
    idx = np.flatnonzero(e) + S.base[li]
    b = S.bucket[idx]
    return [idx[b == j] for j in range(len(EDGES) + 1)]


def encode_seq(v):
    E = len(v)
    best = np.concatenate([[False, False], v])
    for mode, sym in ((1, False), (2, True)):
        pos = np.flatnonzero(v == sym)
        ef = ef_encode(pos, E)
        if len(ef) + 2 < len(best):
            best = np.concatenate([[mode & 1 == 1, mode & 2 == 2], ef])
    return best


def build(text: bytes, shared: bytes) -> bytes:
    S = get_shared(shared)
    present, bloomkeys = present_of(text, S, True)
    parts = []
    for li in range(len(LEVELS)):
        e = S.eligible(li, present) if li else np.ones(S.counts[0], dtype=bool)
        for g in groups(S, li, e):
            if len(g):
                parts.append(encode_seq(present[g]))
    dbits = np.concatenate(parts)
    dbytes = np.packbits(dbits, bitorder="little").tobytes()
    return ribbon_section(bloomkeys, S.budget - len(dbytes), S) + dbytes


RW = 64
RMASK = (1 << RW) - 1
OVH = 1.07          # ribbon slots per key
MAXPLANES = 3
HEAD = 3 + 4 * MAXPLANES
USALT = 0x2545F4914F6CDD1D
PSALT = (0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB)


def mixv(k, salt):
    k = k ^ np.uint64(salt)
    k = k * np.uint64(0xFF51AFD7ED558CCD)
    k ^= k >> np.uint64(33)
    k = k * np.uint64(0xC4CEB9FE1A85EC53)
    k ^= k >> np.uint64(33)
    return k


def ribbon_build(h, c, m):
    """homogeneous ribbon over rows (start hash h, coefficients c), m slots -> bytes."""
    starts = (h % np.uint64(m - RW + 1)).astype(np.int64)
    order = np.argsort(starts, kind="stable")
    tab = [0] * m
    for s, cc in zip(starts[order].tolist(), c[order].tolist()):
        while True:
            t = tab[s]
            if t == 0:
                tab[s] = cc
                break
            cc ^= t
            if cc == 0:
                break
            tz = (cc & -cc).bit_length() - 1
            cc >>= tz
            s += tz
    z = bytearray((m + 7) // 8)
    win = 0
    rnd = 0x853C49E6748FEA9B ^ m
    for i in range(m - 1, -1, -1):
        t = tab[i]
        if t:
            b = ((t >> 1) & win).bit_count() & 1
        else:
            rnd = (rnd * 6364136223846793005 + 1442695040888963407) & RMASK
            b = rnd >> 63
        win = ((win << 1) | b) & RMASK
        if b:
            z[i >> 3] |= 1 << (i & 7)
    return bytes(z)


def ribbon_section(keys, nbytes, S):
    """header + planes, exactly nbytes long."""
    n = len(keys)
    room = nbytes - HEAD
    phis = []
    if n:
        B = room * 8 / (OVH * n)
        for j in range(MAXPLANES):
            f = min(1.0, B - j)
            if f * n * OVH < 2 * RW:
                break
            phis.append(f)
    head = bytearray(nbytes.to_bytes(2, "little") + bytes([len(phis)]))
    body = b""
    if phis:
        tot = sum(phis)
        u = plane_order(keys, S)
        left = room
        for j, f in enumerate(phis):
            mbytes = int(room * f / tot) if j < len(phis) - 1 else left
            left -= mbytes
            m = mbytes * 8
            th = min(65536, int(f * 65536))
            sel = keys[u < th]
            h = mixv(sel, PSALT[j])
            c = mixv(h, 0x5851F42D4C957F2D) | np.uint64(1)
            body += ribbon_build(h, c, m)
            head += (th - 1).to_bytes(2, "little") + mbytes.to_bytes(2, "little")
    out = bytes(head) + bytes(HEAD - len(head)) + body
    return out + bytes(nbytes - len(out))


def ribbon_head(summary):
    np_ = summary[2]
    planes = []
    off = HEAD
    for j in range(np_):
        th = int.from_bytes(summary[3 + 4 * j:5 + 4 * j], "little") + 1
        mbytes = int.from_bytes(summary[5 + 4 * j:7 + 4 * j], "little")
        planes.append((th, mbytes * 8 - RW + 1, off))
        off += mbytes
    return planes


def decode(summary, S, dict_len):
    bits = np.unpackbits(np.frombuffer(summary, dtype=np.uint8, offset=len(summary) - dict_len), bitorder="little").astype(bool)
    present = np.zeros(S.total, dtype=bool)
    p = 0
    for li in range(len(LEVELS)):
        e = S.eligible(li, present) if li else np.ones(S.counts[0], dtype=bool)
        for idx in groups(S, li, e):
            E = len(idx)
            if not E:
                continue
            mode = int(bits[p]) + 2 * int(bits[p + 1])
            p += 2
            if mode == 0:
                present[idx] = bits[p:p + E]
                p += E
                continue
            k = int(bits[p:p + 16].dot(1 << np.arange(16)))
            l = max(0, int(math.floor(math.log2(E / k)))) if k else 0
            p += 16
            vals = np.full(E, mode == 1)
            if k:
                low = bits[p:p + k * l].reshape(k, l).dot(1 << np.arange(l)) if l else np.zeros(k, np.int64)
                p += k * l
                ones = np.flatnonzero(bits[p:])[:k]
                high = ones - np.arange(k)
                p += int(ones[-1]) + 1
                vals[(high << l) | low] = mode != 1
            present[idx] = vals
    absent = ~present
    return int.from_bytes(np.packbits(absent, bitorder="little").tobytes(), "little")


_Q = {}
_D = {}


def plan(query, S):
    bloom = set()
    dmask = 0
    for li, n in enumerate(LEVELS):
        if len(query) < n:
            continue
        for k in keys_of(query, n).tolist():
            if k in S.stopset:
                continue
            g = S.kmap.get(k)
            if g is not None:
                dmask |= 1 << g
            elif n in BLOOM_NS:
                bloom.add(k)
    rows = []
    if bloom:
        ks = np.array(sorted(bloom), dtype=np.uint64)
        u = plane_order(ks, S).tolist()
        hs, cs = [], []
        for j in range(MAXPLANES):
            h = mixv(ks, PSALT[j])
            hs.append(h.tolist())
            cs.append((mixv(h, 0x5851F42D4C957F2D) | np.uint64(1)).tolist())
        for i in range(len(ks)):
            rows.append((u[i], tuple((hs[j][i], cs[j][i]) for j in range(MAXPLANES))))
    return tuple(rows), dmask


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    S = get_shared(shared)
    c = _Q.get(query)
    if c is None:
        c = _Q[query] = plan(query, S)
    rows, dmask = c
    d = _D.get(summary)
    if d is None:
        planes = ribbon_head(summary)
        dict_off = int.from_bytes(summary[:2], "little")
        d = _D[summary] = (planes, decode(summary, S, len(summary) - dict_off))
    planes, absent = d
    if dmask & absent:
        return False
    for u, hc in rows:
        for j, (th, span, off) in enumerate(planes):
            if u >= th:
                break
            h, cc = hc[j]
            s = h % span
            a = off + (s >> 3)
            if (cc & (int.from_bytes(summary[a:a + 9], "little") >> (s & 7))).bit_count() & 1:
                return False
    return True
