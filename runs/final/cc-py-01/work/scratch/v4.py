import math
import zlib
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
LEVELS = (4, 6, 10, 16)
THRESH = {4: 0.25, 6: 0.25, 10: 0.25, 16: 0.25}
CAND = 0.6          # phase-A candidate threshold factor
A_STEP, A_LIMIT = 4, 2000
B_STEP = 5
EDGES = (0.0, 0.03, 0.08, 0.15, 0.3, 0.7, 0.85, 0.92, 0.97, 1.01)
C1 = 0x9E3779B97F4A7C15
M64 = (1 << 64) - 1
HM = np.uint64(0x100000001B3)


def hgrams(buf, n):
    w = max(len(buf) - n + 1, 0)
    h = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        h = (h * HM) ^ buf[j:j + w].astype(np.uint64)
        h ^= h >> np.uint64(29)
    return h


def _rowhash(A, o, n):
    h = np.zeros(A.shape[0], dtype=np.uint64)
    for j in range(o, o + n):
        h = (h * HM) ^ A[:, j].astype(np.uint64)
        h ^= h >> np.uint64(29)
    return h


def hstr(s):
    return int(hgrams(np.frombuffer(s, np.uint8), len(s))[0])


def codes4(buf):
    w = max(len(buf) - 3, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(4):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return c


def present_in(vocab_sorted_h, order, h_unique):
    """bool presence for vocab (given sorted hashes + order map back)"""
    k = np.minimum(np.searchsorted(h_unique, vocab_sorted_h), max(len(h_unique) - 1, 0))
    pres_sorted = h_unique[k] == vocab_sorted_h if len(h_unique) else np.zeros(len(vocab_sorted_h), bool)
    out = np.empty(len(order), bool)
    out[order] = pres_sorted
    return out


# ---------------- shared summary structure
class Shared:
    def __init__(self, levels):
        # levels: list of (n, strings list, pcond array)
        self.levels = []
        self.index = {}
        prev = None
        self.skip = set()
        self.mid = None
        skipcodes = []
        for n, strs, pc in levels:
            if n >= 200:
                self.mid = np.sort(np.array([int.from_bytes(x, 'little') for x in strs], dtype=np.uint64))
                continue
            if n >= 100:
                self.skip.update(strs)
                skipcodes = [int.from_bytes(x, 'little') for x in strs]
                continue
            c = len(strs)
            A = np.frombuffer(b''.join(strs), np.uint8).reshape(c, n) if c else np.zeros((0, n), np.uint8)
            hs = _rowhash(A, 0, n)
            order = np.argsort(hs, kind='stable')
            hsorted = hs[order]
            if prev is not None:
                m, pA, phs, porder = prev
                cols = []
                for o in range(n - m + 1):
                    h = _rowhash(A, o, m)
                    if len(phs):
                        k = np.minimum(np.searchsorted(phs, h), len(phs) - 1)
                        j = porder[k]
                        ok = (phs[k] == h) & (pA[j] == A[:, o:o + m]).all(1)
                        cols.append(np.where(ok, j, -1))
                    else:
                        cols.append(np.full(c, -1, np.int64))
                P = np.stack(cols, 1).astype(np.int64)
            else:
                P = None
            bins = np.digitize(np.asarray(pc, float), EDGES[1:-1])
            li = len(self.levels)
            self.levels.append(dict(n=n, strs=strs, hsorted=hsorted, order=order, parents=P, bins=bins, df=np.asarray(pc, float)))
            self.index.update(zip(strs, zip([li] * c, range(c))))
            prev = (n, A, hsorted, order)
        self.offsets = []
        o = 0
        for L in self.levels:
            self.offsets.append(o)
            o += (len(L['strs']) + 7) // 8
        self.v4codes = None
        if self.levels and self.levels[0]['n'] == 4:
            c = np.array([int.from_bytes(s, 'little') for s in self.levels[0]['strs']] + skipcodes, dtype=np.uint64)
            o = np.argsort(c)
            self.v4sorted = c[o]

    @staticmethod
    def serialize(levels):
        out = [len(levels).to_bytes(2, 'little')]
        for n, strs, pc in levels:
            out.append(n.to_bytes(1, 'little') + len(strs).to_bytes(4, 'little'))
            out.append(b''.join(strs))
            out.append(np.clip(np.round(np.asarray(pc) * 250), 0, 250).astype(np.uint8).tobytes())
        return zlib.compress(b''.join(out), 9)

    @staticmethod
    def parse(blob):
        d = zlib.decompress(blob)
        L = int.from_bytes(d[:2], 'little'); pos = 2
        levels = []
        for _ in range(L):
            n = d[pos]; c = int.from_bytes(d[pos + 1:pos + 5], 'little'); pos += 5
            sl = n % 100
            strs = [d[pos + i * sl:pos + (i + 1) * sl] for i in range(c)]; pos += c * sl
            pc = np.frombuffer(d, np.uint8, c, pos).astype(float) / 250; pos += c
            levels.append((n, strs, pc))
        return Shared(levels)


_SH = {}
_LAST = None
SKIP = None
MIDBAND = None
PREF = 'rare'


def select(full, thresh):
    final = []
    for n, strs, d, pc in full:
        if n not in thresh: continue
        t = thresh[n]
        if isinstance(t, tuple):
            o = np.flatnonzero((d >= t[0]) | ((d >= t[1]) & (pc <= t[2])))
        else:
            o = np.flatnonzero(d >= t)
        o = o[np.argsort(-pc[o], kind='stable')]
        final.append((n, [strs[i] for i in o], pc[o]))
        if n == 4 and SKIP is not None:
            o = np.flatnonzero((d >= SKIP[0]) & (d < SKIP[1]))
            o = o[[strs[i] not in set() for i in o]]
            final.append((104, [strs[i] for i in o], np.zeros(len(o))))
        if n == 4 and MIDBAND is not None:
            o = np.flatnonzero((d >= MIDBAND[0]) & (d < MIDBAND[1]))
            final.append((204, [strs[i] for i in o], np.zeros(len(o))))
    return Shared.serialize(final)



def get_shared(blob):
    s = _SH.get(blob)
    if s is None:
        s = Shared.parse(blob)
        _SH[blob] = s
    return s


# ---------------- training
def train(partitions):
    keep = []
    cnt = {n: [] for n in LEVELS}
    na = 0
    it = iter(partitions)
    idx = 0
    # phase A
    for text in it:
        buf = np.frombuffer(text, np.uint8)
        if idx % A_STEP == 0:
            keep.append(text)
            for n in LEVELS:
                cnt[n].append(np.unique(hgrams(buf, n)))
            na += 1
        idx += 1
        if idx >= A_LIMIT:
            break
    cand = {}
    for n in LEVELS:
        g, c = np.unique(np.concatenate(cnt[n]), return_counts=True)
        cand[n] = g[c >= CAND * THRESH[n] * na]
    del cnt
    # recover strings
    strs = {}
    for n in LEVELS:
        want = cand[n]; found = {}
        for t in keep:
            b = np.frombuffer(t, np.uint8)
            h = hgrams(b, n)
            k = np.minimum(np.searchsorted(want, h), len(want) - 1)
            hit = np.flatnonzero(want[k] == h)
            if len(hit):
                hv = h[hit]
                _, first = np.unique(hv, return_index=True)
                for j in hit[first]:
                    v = int(h[j])
                    if v not in found:
                        found[v] = t[j:j + n]
            if len(found) == len(want):
                break
        strs[n] = [found[int(v)] for v in want if int(v) in found]
    # build candidate structure (pcond placeholder)
    levels = [(n, strs[n], np.zeros(len(strs[n]))) for n in LEVELS]
    sh = Shared(levels)
    df = [np.zeros(len(l['strs'])) for l in sh.levels]
    ap = [np.zeros(len(l['strs'])) for l in sh.levels]
    nb = [0]

    def account(text):
        buf = np.frombuffer(text, np.uint8)
        prev = None
        for li, L in enumerate(sh.levels):
            hu = np.unique(hgrams(buf, L['n']))
            pr = present_in(L['hsorted'], L['order'], hu)
            if L['parents'] is None:
                allp = np.ones(len(pr), bool)
            else:
                ext = np.append(prev, True)
                allp = ext[L['parents']].all(1)
            df[li] += pr; ap[li] += allp
            prev = pr
        nb[0] += 1
    for i, t in enumerate(keep):
        if i % 2 == 0:
            account(t)
    keep = None
    for text in it:
        if idx % B_STEP == 0:
            account(text)
        idx += 1
    N = nb[0]
    global _LAST
    _LAST = [(L['n'], L['strs'], df[li] / N, df[li] / np.maximum(ap[li], 1)) for li, L in enumerate(sh.levels)]
    final = []
    for li, L in enumerate(sh.levels):
        n = L['n']
        sel = df[li] >= THRESH[n] * N
        pc = df[li] / np.maximum(ap[li], 1)
        o = np.flatnonzero(sel)
        o = o[np.argsort(-pc[o], kind='stable')]
        final.append((n, [L['strs'][i] for i in o], pc[o]))
    return Shared.serialize(final)


# ---------------- bit coding
def gamma_bits(v):  # v>=1
    nb = v.bit_length()
    return [0] * (nb - 1) + [(v >> (nb - 1 - i)) & 1 for i in range(nb)]


def gamma_read(bits, pos):
    z = 0
    while bits[pos + z] == 0:
        z += 1
    v = 0
    for i in range(z + 1):
        v = (v << 1) | int(bits[pos + z + i])
    return v, pos + 2 * z + 1


def rice_cost(pos_list, u, k):
    n = len(pos_list)
    if n == 0:
        return 0
    gaps = np.diff(np.concatenate(([-1], pos_list))) - 1
    return int((gaps >> k).sum()) + n * (k + 1)


def encode_bin(x, out):
    """x: bool array. append bits to out (list of np arrays)."""
    u = len(x)
    if u == 0:
        return
    ones = np.flatnonzero(x)
    zeros = np.flatnonzero(~x)
    best = (u + 2, 'raw', None, None)
    for kind, lst in (('o', ones), ('z', zeros)):
        n = len(lst)
        for k in range(0, 8):
            c = rice_cost(lst, u, k) + 2 + 3 + 2 * (n + 1).bit_length() - 1
            if c < best[0]:
                best = (c, kind, k, lst)
    _, kind, k, lst = best
    if kind == 'raw':
        out.append(np.array([0, 0], np.uint8)); out.append(x.astype(np.uint8)); return
    out.append(np.array([1, 0] if kind == 'o' else [0, 1], np.uint8))
    out.append(np.array([(k >> i) & 1 for i in range(3)], np.uint8))
    out.append(np.array(gamma_bits(len(lst) + 1), np.uint8))
    n = len(lst)
    if n == 0:
        return
    gaps = np.diff(np.concatenate(([-1], lst))) - 1
    q = gaps >> k
    un = np.zeros(int(q.sum()) + n, np.uint8)
    un[np.cumsum(q + 1) - 1] = 1
    out.append(un)
    if k:
        out.append(((gaps[:, None] >> np.arange(k)) & 1).astype(np.uint8).ravel())


def decode_bin(bits, pos, u):
    if u == 0:
        return np.zeros(0, bool), pos
    m = (int(bits[pos]), int(bits[pos + 1])); pos += 2
    if m == (0, 0):
        return bits[pos:pos + u].astype(bool), pos + u
    k = int(bits[pos]) | int(bits[pos + 1]) << 1 | int(bits[pos + 2]) << 2; pos += 3
    n, pos = gamma_read(bits, pos); n -= 1
    x = np.zeros(u, bool)
    if n:
        ones = np.flatnonzero(bits[pos:])[:n]
        q = np.diff(np.concatenate(([-1], ones))) - 1
        pos += int(ones[-1]) + 1
        if k:
            r = (bits[pos:pos + n * k].reshape(n, k).astype(np.int64) << np.arange(k)).sum(1)
            pos += n * k
        else:
            r = 0
        gaps = (q << k) | r
        x[np.cumsum(gaps + 1) - 1] = True
    if m == (0, 1):
        x = ~x
    return x, pos


def coded_mask(sh, li, prev):
    L = sh.levels[li]
    if L['parents'] is None:
        return np.ones(len(L['strs']), bool)
    ext = np.append(prev, True)
    return ext[L['parents']].all(1)


RW = 128
RMASK = (1 << RW) - 1
SALTS = (0x1234567, 0x7654321, 0x5555555)
OVER = 1.005


def keyhash(codes, salt):
    h = (codes + np.uint64(salt)) * np.uint64(0x9E3779B97F4A7C15)
    h ^= h >> np.uint64(29)
    h2 = h * np.uint64(0xBF58476D1CE4E5B9)
    h2 ^= h2 >> np.uint64(32)
    h3 = h2 * np.uint64(0x94D049BB133111EB)
    h3 ^= h3 >> np.uint64(29)
    h4 = h3 * np.uint64(0xD6E8FEB86659FD93)
    h4 ^= h4 >> np.uint64(31)
    c = [a | (b << 64) for a, b in zip((h2 | np.uint64(1)).tolist(), h4.tolist())]
    return (h >> np.uint64(32)), c, ((h3 >> np.uint64(40)) & np.uint64(1))


def subset_u(codes, sh=None):
    h = (codes ^ np.uint64(0x2545F4914F6CDD1D)) * np.uint64(0xD6E8FEB86659FD93)
    h ^= h >> np.uint64(32)
    u = (h >> np.uint64(48))  # 16-bit uniform
    if sh is not None and sh.mid is not None and len(sh.mid) and len(codes):
        k = np.minimum(np.searchsorted(sh.mid, codes), len(sh.mid) - 1)
        inm = sh.mid[k] == codes
        if PREF == 'rare':
            inm = ~inm
        u = np.where(inm, np.uint64(32768) + (u >> np.uint64(1)), u >> np.uint64(1))
    return u


def ribbon_build(codes, m, salt):
    hs, cs, bs = keyhash(codes, salt)
    starts = ((hs * np.uint64(m - RW + 1)) >> np.uint64(32)).tolist()
    rows = [0] * m
    rhs = [0] * m
    for s, c, b in zip(starts, cs, bs.tolist()):
        while True:
            r = rows[s]
            if r == 0:
                rows[s] = c
                rhs[s] = b
                break
            c ^= r
            b ^= rhs[s]
            if c == 0:
                if b:
                    return None
                break
            tz = (c & -c).bit_length() - 1
            s += tz
            c >>= tz
    sol = bytearray((m + 7) // 8)
    wv = 0
    wm = (1 << (RW - 1)) - 1
    for i in range(m - 1, -1, -1):
        r = rows[i]
        bit = (rhs[i] ^ (((r >> 1) & wv).bit_count() & 1)) if r else 0
        if bit:
            sol[i >> 3] |= 1 << (i & 7)
        wv = ((wv << 1) | bit) & wm
    return bytes(sol)


def ribbon_fit(codes, maxbits, salt):
    """smallest working m (>=) around OVER*n; returns (m, sol) or None"""
    n = len(codes)
    m = max(int(n * OVER) + RW, RW + 8)
    while m <= maxbits:
        sol = ribbon_build(codes, m, salt)
        if sol is not None:
            return m, sol
        m = int(m * 1.005) + 8
    return None


def build(text, shared):
    budget = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    sh = get_shared(shared)
    buf = np.frombuffer(text, np.uint8)
    out = []
    prev = None
    for li, L in enumerate(sh.levels):
        hu = np.unique(hgrams(buf, L['n']))
        pr = present_in(L['hsorted'], L['order'], hu)
        cm = coded_mask(sh, li, prev)
        for b in range(len(EDGES) - 1):
            sel = cm & (L['bins'] == b)
            encode_bin(pr[sel], out)
        prev = pr & cm
    eb = np.concatenate(out) if out else np.zeros(0, np.uint8)
    nbytes = (len(eb) + 7) // 8
    codes = np.unique(codes4(buf))
    if sh.levels and sh.levels[0]['n'] == 4:
        v = sh.v4sorted
        k = np.minimum(np.searchsorted(v, codes), len(v) - 1)
        codes = codes[v[k] != codes]
    HEAD = 11
    free = budget - (HEAD + nbytes) * 8
    exact = np.packbits(eb, bitorder='little').tobytes()
    r1 = ribbon_fit(codes, free, SALTS[0])
    if r1 is None:
        # fallback: bloom k=1 over everything left
        size = max(free, 8)
        bits = np.zeros(size, bool)
        p = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
        bits[p.astype(np.int64)] = True
        return (nbytes.to_bytes(2, 'little') + b'\x00' * 9 + exact + np.packbits(bits, bitorder='little').tobytes())
    m1, sol1 = r1
    free -= len(sol1) * 8
    u = subset_u(codes, sh)
    m2, sol2, f = 0, b'', 0
    n2 = int((free - RW - 16) / (OVER + 0.01))
    while n2 > 16:
        f = min(65536, int(65536 * n2 / max(len(codes), 1)))
        sub = codes[u < np.uint64(f)]
        r2 = ribbon_fit(sub, free, SALTS[1])
        if r2 is not None:
            m2, sol2 = r2
            break
        n2 = int(n2 * 0.97)
    if not sol2:
        f = 0
    return (nbytes.to_bytes(2, 'little') + m1.to_bytes(3, 'little') + m2.to_bytes(3, 'little')
            + f.to_bytes(3, 'little') + exact + sol1 + sol2)


def decode(summary, sh):
    nbytes = int.from_bytes(summary[:2], 'little')
    m1 = int.from_bytes(summary[2:5], 'little')
    m2 = int.from_bytes(summary[5:8], 'little')
    f = int.from_bytes(summary[8:11], 'little')
    bits = np.unpackbits(np.frombuffer(summary, np.uint8, nbytes, 11), bitorder='little')
    pos = 0
    prev = None
    vecs = []
    for li, L in enumerate(sh.levels):
        cm = coded_mask(sh, li, prev)
        pr = np.zeros(len(L['strs']), bool)
        for b in range(len(EDGES) - 1):
            sel = np.flatnonzero(cm & (L['bins'] == b))
            x, pos = decode_bin(bits, pos, len(sel))
            pr[sel] = x
        vecs.append(np.packbits(pr, bitorder='little').tobytes())
        prev = pr
    vecs = b''.join(vecs)
    rest = summary[11 + nbytes:]
    if m1 == 0:
        return vecs, ('bloom', rest, len(rest) * 8)
    l1 = (m1 + 7) // 8
    sol1 = rest[:l1] + bytes(17)
    sol2 = rest[l1:] + bytes(17)
    return vecs, ('rib', sol1, m1 - RW + 1, sol2, m2 - RW + 1, f)


_SUM = {}
_Q = {}


def query_info(query, sh):
    feats = []
    for li, L in enumerate(sh.levels):
        n = L['n']
        for o in range(len(query) - n + 1):
            r = sh.index.get(query[o:o + n])
            if r is not None:
                feats.append(r)
    codes = []
    for o in range(len(query) - 3):
        s = query[o:o + 4]
        r = sh.index.get(s)
        if r is not None and sh.levels[r[0]]['n'] == 4:
            continue
        if s in sh.skip:
            continue
        codes.append(int.from_bytes(s, 'little'))
    codes = np.array(sorted(set(codes)), dtype=np.uint64)
    if len(codes):
        a = keyhash(codes, SALTS[0])
        b = keyhash(codes, SALTS[1])
        u = subset_u(codes, sh)
        rib = tuple(zip(a[0].tolist(), a[1], a[2].tolist(), b[0].tolist(), b[1], b[2].tolist(), u.tolist()))
        bl = tuple(((c * C1) & M64) >> 32 for c in codes.tolist())
    else:
        rib, bl = (), ()
    # rarest features first
    feats = sorted(set(feats), key=lambda r: sh.levels[r[0]]['df'][r[1]])
    fx = tuple((sh.offsets[li] + (j >> 3), 1 << (j & 7)) for li, j in feats)
    return fx, rib, bl


_CUR = [None, None]
_LS = [None, None]


def may_contain(summary, query, shared):
    if shared is not _CUR[0]:
        _CUR[0] = shared
        _CUR[1] = get_shared(shared)
        _Q.clear()
    qi = _Q.get(query)
    if qi is None:
        qi = query_info(query, _CUR[1])
        _Q[query] = qi
    if summary is _LS[0]:
        d = _LS[1]
    else:
        d = _SUM.get(summary)
        if d is None:
            d = decode(summary, _CUR[1])
            _SUM[summary] = d
        _LS[0] = summary
        _LS[1] = d
    vb, flt = d
    for off, mask in qi[0]:
        if not vb[off] & mask:
            return False
    if flt[0] == 'rib':
        _, sol1, r1, sol2, r2, f = flt
        for h1, c1, b1, h2, c2, b2, u in qi[1]:
            s = (h1 * r1) >> 32
            if ((int.from_bytes(sol1[s >> 3:(s >> 3) + 17], 'little') >> (s & 7)) & c1).bit_count() & 1 != b1:
                return False
            if u < f:
                s = (h2 * r2) >> 32
                if ((int.from_bytes(sol2[s >> 3:(s >> 3) + 17], 'little') >> (s & 7)) & c2).bit_count() & 1 != b2:
                    return False
    else:
        _, bloom, size = flt
        for h in qi[2]:
            x = h % size
            if not (bloom[x >> 3] >> (x & 7)) & 1:
                return False
    return True
