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
        for n, strs, pc in levels:
            hs = np.array([hstr(s) for s in strs], dtype=np.uint64)
            order = np.argsort(hs, kind='stable')
            hsorted = hs[order]
            idx = {s: i for i, s in enumerate(strs)}
            # parents
            if prev is not None:
                m, pidx = prev
                par = []
                for s in strs:
                    ps = [pidx.get(s[o:o + m]) for o in range(n - m + 1)]
                    par.append([p for p in ps if p is not None])
                width = max([len(p) for p in par] + [1])
                P = np.full((len(strs), width), -1, np.int64)
                for i, p in enumerate(par):
                    P[i, :len(p)] = p
            else:
                P = None
            bins = np.digitize(np.asarray(pc, float), EDGES[1:-1])
            self.levels.append(dict(n=n, strs=strs, hsorted=hsorted, order=order, parents=P, bins=bins))
            for s, i in idx.items():
                self.index[s] = (len(self.levels) - 1, i)
            prev = (n, idx)
        self.v4codes = None
        if self.levels and self.levels[0]['n'] == 4:
            c = np.array([int.from_bytes(s, 'little') for s in self.levels[0]['strs']], dtype=np.uint64)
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
            strs = [d[pos + i * n:pos + (i + 1) * n] for i in range(c)]; pos += c * n
            pc = np.frombuffer(d, np.uint8, c, pos).astype(float) / 250; pos += c
            levels.append((n, strs, pc))
        return Shared(levels)


_SH = {}
_LAST = None


def select(full, thresh):
    final = []
    for n, strs, d, pc in full:
        if n not in thresh: continue
        o = np.flatnonzero(d >= thresh[n])
        o = o[np.argsort(-pc[o], kind='stable')]
        final.append((n, [strs[i] for i in o], pc[o]))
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
    size = max(budget - nbytes * 8 - 24, 8)
    codes = np.unique(codes4(buf))
    if sh.levels and sh.levels[0]['n'] == 4:
        v = sh.v4sorted
        k = np.minimum(np.searchsorted(v, codes), len(v) - 1)
        codes = codes[v[k] != codes]
    bits = np.zeros(size, bool)
    p = ((codes * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
    bits[p.astype(np.int64)] = True
    return nbytes.to_bytes(3, 'little') + np.packbits(eb, bitorder='little').tobytes() + np.packbits(bits, bitorder='little').tobytes()


def decode(summary, sh):
    nbytes = int.from_bytes(summary[:3], 'little')
    bits = np.unpackbits(np.frombuffer(summary, np.uint8, nbytes, 3), bitorder='little')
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
    bloom = summary[3 + nbytes:]
    return vecs, bloom, len(bloom) * 8


_SUM = {}
_Q = {}


def query_info(query, shared, sh):
    feats = []
    for li, L in enumerate(sh.levels):
        n = L['n']
        for o in range(len(query) - n + 1):
            r = sh.index.get(query[o:o + n])
            if r is not None:
                feats.append(r)
    hs = []
    v4 = set()
    for o in range(len(query) - 3):
        s = query[o:o + 4]
        r = sh.index.get(s)
        if r is not None and sh.levels[r[0]]['n'] == 4:
            continue
        code = int.from_bytes(s, 'little')
        hs.append(((code * C1) & M64) >> 32)
    # dedupe; keep most specific (longest) features first
    feats = sorted(set(feats), key=lambda r: -r[0])
    return feats, hs


def may_contain(summary, query, shared):
    key = (query, shared)
    qi = _Q.get(key)
    sh = None
    if qi is None:
        sh = get_shared(shared)
        qi = query_info(query, shared, sh)
        _Q[key] = qi
    d = _SUM.get(summary)
    if d is None:
        d = decode(summary, sh or get_shared(shared))
        _SUM[summary] = d
    vecs, bloom, size = d
    for li, j in qi[0]:
        if not (vecs[li][j >> 3] >> (j & 7)) & 1:
            return False
    for h in qi[1]:
        x = h % size
        if not (bloom[x >> 3] >> (x & 7)) & 1:
            return False
    return True
