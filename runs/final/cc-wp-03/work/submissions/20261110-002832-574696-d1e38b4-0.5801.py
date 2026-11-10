import math, os
import numpy as np
BUDGET = 6250
P = 6926
STEP = 10
H4 = float(os.environ.get('H4', '0.5'))       # 4-grams with df >= H4 not recorded
R6 = (float(os.environ.get('L6', '0.35')), float(os.environ.get('U6', '0.7')))
RARE3 = os.environ.get('RARE3', '1') == '1'
SEEN = int(os.environ.get('SEEN', '3'))
SBB = float(os.environ.get('SBB', '5'))
R5 = (0.2, 0.9)
DT16 = 0.2
LOAD = float(os.environ.get('LOAD', '0.95'))
W = 64
HB = 5
M64 = (1 << 64) - 1
C1 = 0x9E3779B97F4A7C15
C2 = 0xC2B2AE3D27D4EB4F
HM = 0x100000001B3
SBK = int(os.environ.get('SBK', '2'))


def raw(buf, n):
    w = len(buf) - n + 1
    if w <= 0:
        return np.zeros(0, np.uint64)
    h = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        h |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return h


def h16(buf, n=16):
    w = len(buf) - n + 1
    if w <= 0:
        return np.zeros(0, np.uint64)
    h = np.full(w, n, dtype=np.uint64)
    for j in range(n):
        h = h * np.uint64(HM) + buf[j:j + w].astype(np.uint64) + np.uint64(1)
    return h


def fp32(c):
    return (c * np.uint64(0xD6E8FEB86659FD93)) >> np.uint64(32)


def fp32_1(c):
    return ((c * 0xD6E8FEB86659FD93) & M64) >> 32


def tag(c, n):
    return c | np.uint64(n << 56)


def sb_pos(keys, nbits):
    h = keys * np.uint64(C2)
    out = []
    for _ in range(SBK):
        h = h * np.uint64(C1) + np.uint64(0x632BE59BD9B4E019)
        out.append(((h >> np.uint64(20)) % np.uint64(nbits)).astype(np.int64))
    return out


def sb_pos1(key, nbits):
    h = (key * C2) & M64
    out = []
    for _ in range(SBK):
        h = (h * C1 + 0x632BE59BD9B4E019) & M64
        out.append((h >> 20) % nbits)
    return out


def train(partitions):
    acc = {3: [], 4: [], 5: [], 6: [], 16: []}
    cnt = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        cnt += 1
        b = np.frombuffer(text, np.uint8)
        for n in (3, 4, 5, 6):
            acc[n].append(np.unique(raw(b, n)))
        acc[16].append(np.unique(h16(b)))
    res = {}
    for n in acc:
        g, c = np.unique(np.concatenate(acc[n]), return_counts=True)
        acc[n] = None
        res[n] = (g, c)
    g, c = res[4]
    stop4 = g[c >= math.ceil(H4 * cnt)]
    seen = np.concatenate([tag(res[3][0][res[3][1] >= SEEN], 3), tag(g[(c >= SEEN) & (c < math.ceil(H4 * cnt))], 4)])
    g, c = res[5]
    mid5 = np.unique(fp32(g[(c >= math.ceil(R5[0] * cnt)) & (c < math.ceil(R5[1] * cnt))]))
    g, c = res[6]
    mid6 = np.unique(fp32(g[(c >= math.ceil(R6[0] * cnt)) & (c < math.ceil(R6[1] * cnt))]))
    g, c = res[16]
    d16 = np.unique(fp32(g[c >= math.ceil(DT16 * cnt)]))
    nbits = max(64, int(len(seen) * SBB))
    nbits = (nbits + 7) // 8 * 8
    sb = np.zeros(nbits, bool)
    for p in sb_pos(seen, nbits):
        sb[p] = True
    hdr = np.array([len(stop4), len(mid6), len(d16), nbits, len(mid5)], dtype='<u8')
    return (hdr.tobytes() + stop4.astype('<u4').tobytes() + mid6.astype('<u4').tobytes()
            + d16.astype('<u4').tobytes() + np.packbits(sb, bitorder='little').tobytes() + mid5.astype('<u4').tobytes())


_P = {}


def parse(shared):
    r = _P.get(shared)
    if r is None:
        hdr = [int(x) for x in np.frombuffer(shared, '<u8', 5)]
        o = 40
        stop4 = np.frombuffer(shared, '<u4', hdr[0], o); o += 4 * hdr[0]
        mid6 = np.frombuffer(shared, '<u4', hdr[1], o).astype(np.uint64); o += 4 * hdr[1]
        d16 = np.frombuffer(shared, '<u4', hdr[2], o).astype(np.uint64); o += 4 * hdr[2]
        nbits = hdr[3]
        sbb = np.frombuffer(shared, np.uint8, nbits // 8, o)
        sb = np.unpackbits(sbb, bitorder='little').astype(bool)
        o += nbits // 8
        mid5 = np.frombuffer(shared, '<u4', hdr[4], o).astype(np.uint64)
        nb16 = (len(d16) + 7) // 8
        fbytes = BUDGET - math.ceil(len(shared) / P) - nb16 - HB
        seg = (fbytes * 8) // 3
        r = dict(stop4=stop4.astype(np.uint64), mid6=mid6, d16=d16, sb=sb, sbb=bytes(sbb), nbits=nbits,
                 nb16=nb16, fbytes=fbytes, seg=seg, stop4set=frozenset(stop4.tolist()), mid6set=frozenset(mid6.tolist()), mid5=mid5, mid5set=frozenset(mid5.tolist()),
                 d16map={int(x): j for j, x in enumerate(d16)})
        _P[shared] = r
    return r


def isin_sorted(x, d):
    if len(d) == 0:
        return np.zeros(len(x), bool)
    i = np.searchsorted(d, x)
    i[i >= len(d)] = 0
    return d[i] == x


def in_sb(keys, S):
    m = np.ones(len(keys), bool)
    for p in sb_pos(keys, S['nbits']):
        m &= S['sb'][p]
    return m


def mix(keys):
    h = keys * np.uint64(C1)
    h ^= h >> np.uint64(29)
    h *= np.uint64(0xBF58476D1CE4E5B9)
    h ^= h >> np.uint64(32)
    h *= np.uint64(0x94D049BB133111EB)
    h ^= h >> np.uint64(29)
    return h


def mix1(k):
    h = (k * C1) & M64
    h ^= h >> 29
    h = (h * 0xBF58476D1CE4E5B9) & M64
    h ^= h >> 32
    h = (h * 0x94D049BB133111EB) & M64
    h ^= h >> 29
    return h


def xslots(h, seg):
    a = ((h & np.uint64(0xFFFFF)) % np.uint64(seg)).astype(np.int64)
    b = (((h >> np.uint64(20)) & np.uint64(0xFFFFF)) % np.uint64(seg)).astype(np.int64) + seg
    c = (((h >> np.uint64(40)) & np.uint64(0xFFFFF)) % np.uint64(seg)).astype(np.int64) + 2 * seg
    fp = (h >> np.uint64(63)).astype(np.uint8)
    sh = ((h >> np.uint64(60)) & np.uint64(7)).astype(np.int64) * 0  # unused
    return np.stack([a, b, c], 1), fp


def xslots1(h, seg):
    return ((h & 0xFFFFF) % seg, ((h >> 20) & 0xFFFFF) % seg + seg, ((h >> 40) & 0xFFFFF) % seg + 2 * seg, h >> 63)


def samp(keys):
    return (mix(keys ^ np.uint64(0x5555555555555555)) >> np.uint64(48)).astype(np.int64)


def samp1(k):
    return mix1(k ^ 0x5555555555555555) >> 48


def rslots(h, m):
    st = ((h >> np.uint64(32)) * np.uint64(m - W + 1) >> np.uint64(32)).astype(np.int64)
    co = mix(h ^ np.uint64(0x2545F4914F6CDD1D)) | np.uint64(1)
    fp = (h & np.uint64(1)).astype(np.int64)
    return st, co, fp


def rslots1(h, m):
    return ((h >> 32) * (m - W + 1)) >> 32, mix1(h ^ 0x2545F4914F6CDD1D) | 1, h & 1


def rib_build(starts, coefs, vals, m):
    coef = [0] * m
    val = [0] * m
    for s, c, v in zip(starts, coefs, vals):
        while True:
            cs = coef[s]
            if cs == 0:
                coef[s] = c; val[s] = v
                break
            c ^= cs; v ^= val[s]
            if c == 0:
                if v:
                    return None
                break
            tz = (c & -c).bit_length() - 1
            c >>= tz; s += tz
    sol = bytearray(m)
    win = 0
    M63 = (1 << (W - 1)) - 1
    for i in range(m - 1, -1, -1):
        c = coef[i]
        if c:
            bt = (val[i] ^ ((c >> 1) & win).bit_count()) & 1
            sol[i] = bt
        else:
            bt = 0
        win = ((win << 1) | bt) & M63
    return sol


def peel(S, n, nslots):
    cnt = np.bincount(S.ravel(), minlength=nslots)
    kid = np.arange(n, dtype=np.float64)
    sm = np.bincount(S.ravel(), weights=np.repeat(kid, 3), minlength=nslots)
    alive = np.ones(n, bool)
    order = []
    while True:
        q = np.nonzero(cnt == 1)[0]
        if len(q) == 0:
            break
        ks = np.rint(sm[q]).astype(np.int64)
        ks, ix = np.unique(ks, return_index=True)
        q = q[ix]
        ok = alive[ks]
        ks = ks[ok]; q = q[ok]
        if len(ks) == 0:
            break
        alive[ks] = False
        order.append((ks, q))
        ss = S[ks].ravel()
        cnt -= np.bincount(ss, minlength=nslots)
        sm -= np.bincount(ss, weights=np.repeat(ks.astype(np.float64), 3), minlength=nslots)
    if alive.any():
        return None
    return order


def build(text, shared):
    S = parse(shared)
    b = np.frombuffer(text, np.uint8)
    seg = S['seg']; nslots = 3 * seg
    bm = np.zeros(S['nb16'] * 8, bool)
    d16 = S['d16']
    if len(d16):
        h = np.unique(fp32(h16(b)))
        i = np.searchsorted(d16, h); i[i >= len(d16)] = 0
        bm[i[d16[i] == h]] = True
    mand = []
    if RARE3:
        c3 = tag(np.unique(raw(b, 3)), 3)
        mand.append(c3[~in_sb(c3, S)])
    c4 = np.unique(raw(b, 4))
    c4 = c4[~isin_sorted(c4, S['stop4'])]
    t4 = tag(c4, 4)
    rare = ~in_sb(t4, S)
    r4 = t4[rare]
    mand.append(r4)
    mand.append(r4 ^ np.uint64(1 << 55))       # second sub-key -> fpr 1/4
    opt = [t4[~rare]]
    c6 = np.unique(raw(b, 6))
    c6 = c6[isin_sorted(fp32(c6), S['mid6'])]
    opt.append(tag(c6, 6))
    c5 = np.unique(raw(b, 5))
    c5 = tag(c5[isin_sorted(fp32(c5), S['mid5'])], 5)
    mand = np.concatenate(mand); opt = np.concatenate(opt + [c5])
    sm_m = samp(mand)
    sm_o = samp(opt)
    sm_o[len(opt) - len(c5):] += 65536
    m = S['fbytes'] * 8
    cap = int(m * LOAD)
    while True:
        if len(mand) > cap:
            tm = max(int(np.sort(sm_m)[cap]) - 1, 0); to = 0
            keys = np.concatenate([mand[sm_m <= tm], opt[sm_o <= to]])
        else:
            tm = 65535
            room = cap - len(mand)
            to = 0xFFFFFF if len(opt) <= room else max(int(np.sort(sm_o)[room]) - 1, 0)
            keys = np.concatenate([mand, opt[sm_o <= to]])
        st, co, fp = rslots(mix(keys), m)
        sol = rib_build(st.tolist(), co.tolist(), fp.tolist(), m)
        if sol is not None:
            break
        cap = int(cap * 0.98)
    hdr = bytes([tm & 255, tm >> 8, to & 255, (to >> 8) & 255, to >> 16])
    fb = np.frombuffer(bytes(sol), np.uint8)
    return np.packbits(bm, bitorder='little').tobytes() + hdr + np.packbits(fb, bitorder='little').tobytes()


_C = {}


def in_sb1(key, S):
    sbb = S['sbb']
    for p in sb_pos1(key, S['nbits']):
        if not (sbb[p >> 3] >> (p & 7)) & 1:
            return False
    return True


def qkeys(q, shared):
    k = (q, shared)
    r = _C.get(k)
    if r is None:
        S = parse(shared)
        seg = S['seg']
        off = S['nb16'] * 8 + 8 * HB
        d16 = []
        if len(q) >= 16:
            for h in fp32(h16(np.frombuffer(q, np.uint8))).tolist():
                j = S['d16map'].get(h)
                if j is not None:
                    d16.append(j)
        mand = []; opt = []
        L = len(q)
        if RARE3:
            for a in range(L - 2):
                c = int.from_bytes(q[a:a + 3], 'little') | (3 << 56)
                if not in_sb1(c, S):
                    mand.append(c)
        for a in range(L - 3):
            c = int.from_bytes(q[a:a + 4], 'little')
            if c in S['stop4set']:
                continue
            t = c | (4 << 56)
            if in_sb1(t, S):
                opt.append(t)
            else:
                mand.append(t); mand.append(t ^ (1 << 55))
        for a in range(L - 5):
            c = int.from_bytes(q[a:a + 6], 'little')
            if fp32_1(c) in S['mid6set']:
                opt.append(c | (6 << 56))
        opt2 = []
        for a in range(L - 4):
            c = int.from_bytes(q[a:a + 5], 'little')
            if fp32_1(c) in S['mid5set']:
                opt2.append(c | (5 << 56))
        xs = []
        m = S['fbytes'] * 8
        for lst, im, add in ((mand, True, 0), (opt, False, 0), (opt2, False, 65536)):
            for t in dict.fromkeys(lst):
                h = mix1(t)
                st, co, fp = rslots1(h, m)
                xs.append((im, samp1(t) + add, off // 8 + (st >> 3), st & 7, co, fp))
        r = (tuple(dict.fromkeys(d16)), tuple(xs), S['nb16'])
        _C[k] = r
    return r


def may_contain(summary, query, shared):
    s = summary
    d16, xs, o = qkeys(query, shared)
    for p in d16:
        if not (s[p >> 3] >> (p & 7)) & 1:
            return False
    if xs:
        rm = s[o] | (s[o + 1] << 8)
        ro = s[o + 2] | (s[o + 3] << 8) | (s[o + 4] << 16)
        for im, sh, o8, sb, co, fp in xs:
            if sh > (rm if im else ro):
                continue
            if ((int.from_bytes(s[o8:o8 + 9], 'little') >> sb) & co).bit_count() & 1 != fp:
                return False
    return True
