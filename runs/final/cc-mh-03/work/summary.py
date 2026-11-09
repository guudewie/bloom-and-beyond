import math
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
# per gram length: df level thresholds (level = number of thresholds <= df)
LEVELS = {3: (0.03,),
          4: (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999),
          6: (0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999),
          10: (0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999),
          15: (0.3, 0.6)}
# levels >= DICT_FROM[n] are exact dictionary bits (except the top level, ignored)
DICT_FROM = {4: 1, 6: 1, 10: 1}
IGNORE_TOP = False
# r per level (fingerprint layers) for non-dict levels
R = {3: (3, 0), 4: (1,), 5: (1,), 6: (1,), 8: (1,), 12: (1,), 15: (0, 1, 0), 16: (1,)}
# filter units in priority order: (n, layer)
UNITS = ((4, 1), (15, 1), (3, 1), (3, 2), (3, 3), (5, 1), (6, 1), (8, 1), (12, 1), (16, 1))
SAMPLE = 8
CHUNK = 40
RIB_W = 128
RIB_RATIO = 1.02
RANS_MIN = 0.03
PB = 15
RM = 1 << PB
RL = 1 << 23
M64 = (1 << 64) - 1
P = 0x100000001B3
C1 = 0x9E3779B97F4A7C15
C2 = 0xBF58476D1CE4E5B9
C3 = 0x94D049BB133111EB
LENS = tuple(sorted(set(LEVELS) | set(R)))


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


def unit_hash(h, u):
    h = (h ^ ((u + 1) * C3 & M64)) * C1 & M64
    h ^= h >> 31
    h = h * C2 & M64
    h ^= h >> 32
    return h


def unit_hash_np(h, u):
    h = (h ^ np.uint64((u + 1) * C3 & M64)) * np.uint64(C1)
    h ^= h >> np.uint64(31)
    h *= np.uint64(C2)
    h ^= h >> np.uint64(32)
    return h


def uniq(a):
    if len(a) == 0:
        return a
    a = np.sort(a)
    keep = np.empty(len(a), bool)
    keep[0] = True
    np.not_equal(a[1:], a[:-1], out=keep[1:])
    return a[keep]


# ---------------------------------------------------------------- train
def train(partitions):
    need = {n: min(LEVELS[n]) for n in LEVELS}
    acc = {n: (np.zeros(0, np.uint32), np.zeros(0, np.int64)) for n in LEVELS}
    chunk = {n: [] for n in LEVELS}
    total = 0

    def flush():
        for n in LEVELS:
            if not chunk[n]:
                continue
            k, c = np.unique(np.concatenate(chunk[n]), return_counts=True)
            keep = c >= max(2, int(0.6 * need[n] * len(chunk[n])))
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
        for n in LEVELS:
            chunk[n].append(uniq((hashes(text, n) >> np.uint64(32)).astype(np.uint32)))
        if total % CHUNK == 0:
            flush()
    flush()
    out = []
    for n in LENS:
        th = LEVELS.get(n, ())
        out.append(np.array([n, len(th)], '<u4'))
        if not th:
            continue
        k, c = acc[n]
        df = c / max(total, 1)
        lv = np.searchsorted(np.array(th), df, side='right')
        arrs = [np.sort(k[lv == L]).astype('<u4') for L in range(1, len(th) + 1)]
        ps = [float(df[lv == L].mean()) if (lv == L).any() else 0.5 for L in range(1, len(th) + 1)]
        out.append(np.array([len(a) for a in arrs], '<u4'))
        out.append(np.array([min(65535, max(0, round(p * 65535))) for p in ps], '<u2'))
        if len(th) % 2:
            out.append(np.zeros(1, '<u2'))
        out.extend(arrs)
    return b''.join(x.tobytes() for x in out)


_PS = {}


def parse_shared(shared):
    """-> {n: [keys array per level 1..]}"""
    pos = 0
    tabs = {}
    while pos < len(shared):
        n, nl = np.frombuffer(shared, '<u4', 2, pos); pos += 8
        n, nl = int(n), int(nl)
        if nl == 0:
            tabs[n] = []
            continue
        sizes = np.frombuffer(shared, '<u4', nl, pos); pos += 4 * nl
        ps = np.frombuffer(shared, '<u2', nl, pos) / 65535.0; pos += 2 * (nl + nl % 2)
        arrs = []
        for s in sizes:
            arrs.append(np.frombuffer(shared, '<u4', int(s), pos)); pos += 4 * int(s)
        tabs[n] = arrs
        _PS[n] = ps.tolist()
    return tabs


def layout(tabs):
    """dict segments: list of (n, level, size) in bitmap order."""
    segs = []
    for n in LENS:
        arrs = tabs.get(n, [])
        top = len(arrs)
        for L in range(1, top + 1):
            if L >= DICT_FROM.get(n, 99) and not (IGNORE_TOP and L == top):
                segs.append((n, L, len(arrs[L - 1]), _PS[n][L - 1]))
    return segs


def r_of(n, L):
    r = R.get(n)
    if r is None:
        return 0
    if L >= DICT_FROM.get(n, 99):
        return 0
    if IGNORE_TOP and L == len(LEVELS.get(n, ())) and L > 0:
        return 0
    return r[L] if L < len(r) else r[-1]


# ---------------------------------------------------------------- bit coding
class BitW:
    def __init__(self):
        self.parts = []

    def add(self, bits):
        self.parts.append(np.asarray(bits, dtype=np.uint8))

    def num(self, v, w):
        self.add((v >> np.arange(w)) & 1)

    def bytes(self):
        a = np.concatenate(self.parts) if self.parts else np.zeros(0, np.uint8)
        return np.packbits(a, bitorder='little').tobytes()


def ef_l(n, U):
    return max(0, int(math.floor(math.log2(U / n))))


def ef_cost(n, U):
    if n == 0:
        return 0
    l = ef_l(n, U)
    return n * l + n + (U >> l) + 1


def ef_write(w, x, U):
    n = len(x)
    if n == 0:
        return
    l = ef_l(n, U)
    if l:
        lo = (x & ((1 << l) - 1)).astype(np.int64)
        w.add(((lo[:, None] >> np.arange(l)) & 1).ravel())
    hi = (x >> l) + np.arange(n)
    hb = np.zeros(n + (U >> l) + 1, np.uint8); hb[hi] = 1
    w.add(hb)


def ef_read(bits, pos, n, U):
    l = ef_l(n, U)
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


# ---------------------------------------------------------------- rANS over 8-entry symbols
_TABLES = {}


def rans_table(p):
    key = round(p, 6)
    t = _TABLES.get(key)
    if t is not None:
        return t
    pc = np.array([bin(v).count('1') for v in range(256)])
    pr = p ** pc * (1 - p) ** (8 - pc)
    f = np.maximum(1, np.floor(pr * RM)).astype(np.int64)
    f[np.argmax(f)] += RM - f.sum()
    c = np.concatenate([[0], np.cumsum(f)[:-1]])
    slot = np.repeat(np.arange(256), f)
    t = (f.tolist(), c.tolist(), slot.tolist())
    _TABLES[key] = t
    return t


def rans_encode(syms, tabs_):
    # syms, tabs_: parallel lists; encode in reverse
    x = RL
    out = bytearray()
    for sy, (f, c, _) in zip(reversed(syms), reversed(tabs_)):
        fs = f[sy]
        xmax = ((RL >> PB) << 8) * fs
        while x >= xmax:
            out.append(x & 255)
            x >>= 8
        x = (x // fs << PB) + x % fs + c[sy]
    out += x.to_bytes(4, 'little')
    out.reverse()
    return bytes(out)


def rans_decode(data, pos, plan):
    # plan: list of (count, table); returns list of symbols
    x = int.from_bytes(data[pos:pos + 4], 'big')
    pos += 4
    res = []
    mask = RM - 1
    for cnt, (f, c, slot) in plan:
        for _ in range(cnt):
            sl = x & mask
            sy = slot[sl]
            x = f[sy] * (x >> PB) + sl - c[sy]
            while x < RL:
                x = (x << 8) | data[pos]
                pos += 1
            res.append(sy)
    return res


# ---------------------------------------------------------------- ribbon
def rib_coef(h):
    return (((h * 0x9E3779B97F4A7C15) * 0xD6E8FEB86659FD93 >> (128 - RIB_W)) & ((1 << RIB_W) - 1)) | 1


def rib_build(hs, m):
    w = RIB_W
    coef = [0] * m
    val = [0] * m
    span = m - w + 1
    mask = (1 << w) - 1
    for h in hs:
        i = ((h & 0xFFFFFFFF) * span) >> 32
        c = rib_coef(h)
        v = (h >> 32) & 1
        while True:
            ci = coef[i]
            if ci == 0:
                coef[i] = c; val[i] = v
                break
            c ^= ci; v ^= val[i]
            if c == 0:
                if v:
                    return None
                break
            tz = (c & -c).bit_length() - 1
            i += tz; c >>= tz
    S = 0
    Z = 0
    for i in range(m - 1, -1, -1):
        ci = coef[i]
        z = (val[i] ^ ((ci >> 1) & S).bit_count() & 1) if ci else 0
        S = ((S << 1) | z) & mask
        if z:
            Z |= 1 << i
    return Z.to_bytes((m + 7) // 8, 'little')


# ---------------------------------------------------------------- build
def build(text, shared):
    budget = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    tabs = parse_shared(shared)
    segs = layout(tabs)
    seg_index = {(n, L): i for i, (n, L, _, _) in enumerate(segs)}
    seg_start = np.cumsum([0] + [s for _, _, s, _ in segs])
    present = np.zeros(int(seg_start[-1]), np.uint8)
    unit_items = {u: [] for u in range(len(UNITS))}
    approx = 0
    done = set()
    for n in LENS:
        if n not in LEVELS and n != UNITS[0][0] and approx * RIB_RATIO > budget * 8:
            continue
        h = uniq(hashes(text, n))
        approx = max(approx, len(h))
        done.add(n)
        k32 = (h >> np.uint64(32)).astype(np.uint32)
        arrs = tabs.get(n, [])
        lev = np.zeros(len(h), np.int64)
        pos_in = np.zeros(len(h), np.int64)
        for L, a in enumerate(arrs, 1):
            if len(a) == 0:
                continue
            at = np.minimum(np.searchsorted(a, k32), len(a) - 1)
            hit = a[at] == k32
            lev[hit] = L
            pos_in[hit] = at[hit]
        for L in range(1, len(arrs) + 1):
            si = seg_index.get((n, L))
            if si is not None:
                sel = lev == L
                present[seg_start[si] + pos_in[sel]] = 1
        rl = np.array([r_of(n, L) for L in range(len(arrs) + 1)])
        r = rl[lev]
        for u, (un, ul) in enumerate(UNITS):
            if un == n:
                unit_items[u].append(h[r >= ul])
    w = BitW()
    rsyms = []
    rtabs = []
    for si, (n, L, U, p) in enumerate(segs):
        if U == 0:
            continue
        seg = present[seg_start[si]:seg_start[si + 1]]
        ones = np.flatnonzero(seg)
        n1 = len(ones)
        c_raw = U
        c1 = ef_cost(n1, U) + width(U)
        c0 = ef_cost(U - n1, U) + width(U)
        best = min(c_raw, c1, c0)
        if min(p, 1 - p) >= RANS_MIN:
            pad = (-U) % 8
            fill = 1 if p >= 0.5 else 0
            sb = np.concatenate([seg, np.full(pad, fill, np.uint8)])
            sy = np.packbits(sb, bitorder='little')
            t = rans_table(p)
            cr = float(-np.log2(np.array(t[0])[sy] / RM).sum()) + 8
            if cr < best:
                w.num(3, 2)
                rsyms.extend(sy.tolist())
                rtabs.extend([t] * len(sy))
                continue
        if best == c_raw:
            w.num(0, 2); w.add(seg)
        elif best == c1:
            w.num(1, 2); w.num(n1, width(U)); ef_write(w, ones, U)
        else:
            w.num(2, 2); w.num(U - n1, width(U)); ef_write(w, np.flatnonzero(seg == 0), U)
    efb = w.bytes()
    dbytes = len(efb).to_bytes(2, 'little') + efb + (rans_encode(rsyms, rtabs) if rsyms else b'')
    out = [len(dbytes).to_bytes(2, 'little'), dbytes]
    left = budget - 2 - len(dbytes)
    for u in range(len(UNITS)):
        if UNITS[u][0] not in done:
            continue
        if left < 6 + RIB_W // 8 + 4:
            break
        items = np.concatenate(unit_items[u]) if unit_items[u] else np.zeros(0, np.uint64)
        items = unit_hash_np(uniq(items), u)
        avail = (left - 5) * 8
        frac = 256
        need = int(len(items) * RIB_RATIO) + RIB_W + 8
        if need > avail:
            frac = int(256 * (avail - RIB_W - 8) / max(1.0, len(items) * RIB_RATIO * 1.03))
            if frac < 1:
                continue
            items = items[(items >> np.uint64(56)) < np.uint64(frac)]
            need = int(len(items) * RIB_RATIO) + RIB_W + 8
        hs = items.tolist()
        m = need
        Z = None
        while m <= avail:
            Z = rib_build(hs, m)
            if Z is not None:
                break
            m += max(16, m // 100)
        if Z is None:
            continue
        out.append(bytes([u, frac - 1])); out.append(m.to_bytes(3, 'little')); out.append(Z)
        left -= 5 + len(Z)
    return b''.join(out)


# ---------------------------------------------------------------- query
_SH = {}
_DEC = {}
_Q = {}


def _shared_info(shared):
    info = _SH.get(shared)
    if info is None:
        tabs = parse_shared(shared)
        segs = layout(tabs)
        seg_index = {(n, L): i for i, (n, L, _, _) in enumerate(segs)}
        seg_start = np.cumsum([0] + [s for _, _, s, _ in segs]).tolist()
        kmap = {}
        for n, arrs in tabs.items():
            for L, a in enumerate(arrs, 1):
                si = seg_index.get((n, L))
                base = seg_start[si] if si is not None else -1
                for j, k in enumerate(a.tolist()):
                    kmap[(n << 32) | k] = (L, base + j if si is not None else -1)
        info = (segs, kmap)
        _SH[shared] = info
    return info


def _decode(summary, segs):
    d = _DEC.get(summary)
    if d is not None:
        return d
    L = int.from_bytes(summary[:2], 'little')
    E = int.from_bytes(summary[2:4], 'little')
    bits = np.unpackbits(np.frombuffer(summary, np.uint8, E, 4), bitorder='little')
    pos = 0
    parts = []
    plan = []
    for (_, _, U, p) in segs:
        if U == 0:
            continue
        mode = int(bits[pos]) | int(bits[pos + 1]) << 1; pos += 2
        if mode == 3:
            parts.append(('r', U))
            plan.append(((U + 7) // 8, rans_table(p)))
            continue
        if mode == 0:
            parts.append(bits[pos:pos + U]); pos += U
        else:
            wd = width(U)
            n = int(bits[pos:pos + wd].astype(np.int64) @ (1 << np.arange(wd))); pos += wd
            seg = np.zeros(U, np.uint8) if mode == 1 else np.ones(U, np.uint8)
            if n:
                x, pos = ef_read(bits, pos, n, U)
                seg[x] = 1 if mode == 1 else 0
            parts.append(seg)
    if plan:
        sy = np.unpackbits(np.array(rans_decode(summary, 4 + E, plan), np.uint8), bitorder='little')
    q = 0
    out = []
    for x in parts:
        if isinstance(x, tuple):
            U = x[1]
            out.append(sy[q:q + U])
            q += (U + 7) // 8 * 8
        else:
            out.append(x)
    allb = np.concatenate(out) if out else np.zeros(0, np.uint8)
    units = []
    off = 2 + L
    while off + 5 <= len(summary):
        u = summary[off]
        frac = summary[off + 1] + 1
        m = int.from_bytes(summary[off + 2:off + 5], 'little')
        off += 5
        units.append((u, frac, m, off))
        off += (m + 7) // 8
    d = (np.packbits(allb, bitorder='little').tobytes(), units)
    _DEC[summary] = d
    return d


def _query(query, kmap):
    r = _Q.get(query)
    if r is not None:
        return r
    di = set()
    uh = [[] for _ in UNITS]
    for n in LENS:
        for i in range(len(query) - n + 1):
            h = hash1(query[i:i + n])
            e = kmap.get((n << 32) | (h >> 32))
            L, idx = e if e is not None else (0, -1)
            if idx >= 0:
                di.add(idx)
                continue
            rr = r_of(n, L)
            for u, (un, ul) in enumerate(UNITS):
                if un == n and rr >= ul:
                    hu = unit_hash(h, u)
                    uh[u].append((hu & 0xFFFFFFFF, rib_coef(hu), (hu >> 32) & 1, hu >> 56))
    r = (tuple(sorted(di)), tuple(tuple(set(x)) for x in uh))
    _Q[query] = r
    return r


def may_contain(summary, query, shared):
    segs, kmap = _shared_info(shared)
    di, uh = _query(query, kmap)
    D, units = _decode(summary, segs)
    for i in di:
        if not (D[i >> 3] >> (i & 7)) & 1:
            return False
    nb = (RIB_W >> 3) + 2
    for u, frac, m, off in units:
        items = uh[u]
        if not items:
            continue
        span = m - RIB_W + 1
        for lo, c, v, t in items:
            if t >= frac:
                continue
            s = (lo * span) >> 32
            x = int.from_bytes(summary[off + (s >> 3):off + (s >> 3) + nb], 'little') >> (s & 7)
            if ((x & c).bit_count() & 1) != v:
                return False
    return True
