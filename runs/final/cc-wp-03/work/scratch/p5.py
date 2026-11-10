import math, os
import numpy as np
BUDGET = 6250
P = 6926
STEP = 10
H4 = float(os.environ.get('H4', '0.7'))      # 4-grams with df >= H4 are not recorded
SEEN = 3                                       # sample count at which a gram counts as "seen" (not rare)
R6 = (float(os.environ.get('L6', '0.35')), float(os.environ.get('U6', '0.5')))
DT16 = 0.2
M64 = (1 << 64) - 1
C1 = 0x9E3779B97F4A7C15
C2 = 0xC2B2AE3D27D4EB4F
HM = 0x100000001B3
SBK = 3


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


def tag(c, n):
    return c | np.uint64(n << 56)


def sb_pos(keys, nbits):
    """positions of tagged keys in the shared bloom (vectorised), shape (SBK, len)"""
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
    acc = {3: [], 4: [], 6: [], 16: []}
    cnt = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        cnt += 1
        b = np.frombuffer(text, np.uint8)
        for n in (3, 4, 6):
            acc[n].append(np.unique(raw(b, n)))
        acc[16].append(np.unique(h16(b)))
    res = {}
    for n in acc:
        g, c = np.unique(np.concatenate(acc[n]), return_counts=True)
        acc[n] = None
        res[n] = (g, c)
    g, c = res[4]
    stop4 = g[c >= math.ceil(H4 * cnt)]
    seen = [tag(res[3][0][res[3][1] >= SEEN], 3), tag(g[(c >= SEEN) & (c < math.ceil(H4 * cnt))], 4)]
    seen = np.concatenate(seen)
    g, c = res[6]
    mid6 = g[(c >= math.ceil(R6[0] * cnt)) & (c < math.ceil(R6[1] * cnt))]
    g, c = res[16]
    d16 = g[c >= math.ceil(DT16 * cnt)]
    nbits = max(64, int(len(seen) * 10))
    nbits = (nbits + 7) // 8 * 8
    sb = np.zeros(nbits, bool)
    for p in sb_pos(seen, nbits):
        sb[p] = True
    hdr = np.array([len(stop4), len(mid6), len(d16), nbits], dtype='<u8')
    return (hdr.tobytes() + stop4.astype('<u4').tobytes() + mid6.astype('<u8').tobytes()
            + d16.astype('<u8').tobytes() + np.packbits(sb, bitorder='little').tobytes())


_P = {}


def parse(shared):
    r = _P.get(shared)
    if r is None:
        hdr = [int(x) for x in np.frombuffer(shared, '<u8', 4)]
        o = 32
        stop4 = np.frombuffer(shared, '<u4', hdr[0], o); o += 4 * hdr[0]
        mid6 = np.frombuffer(shared, '<u8', hdr[1], o); o += 8 * hdr[1]
        d16 = np.frombuffer(shared, '<u8', hdr[2], o); o += 8 * hdr[2]
        nbits = hdr[3]
        sbb = np.frombuffer(shared, np.uint8, nbits // 8, o)
        sb = np.unpackbits(sbb, bitorder='little').astype(bool)
        nb16 = (len(d16) + 7) // 8
        size = (BUDGET - math.ceil(len(shared) / P) - nb16) * 8
        r = dict(stop4=stop4.astype(np.uint64), mid6=mid6, d16=d16, sb=sb, sbb=bytes(sbb), nbits=nbits,
                 nb16=nb16, size=size, stop4set=frozenset(stop4.tolist()), mid6set=frozenset(mid6.tolist()),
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


def bloom_pos(keys, k, size):
    """keys: tagged uint64 array -> list of position arrays for k hashes"""
    h = keys * np.uint64(C1)
    out = []
    for _ in range(k):
        out.append(((h >> np.uint64(24)) % np.uint64(size)).astype(np.int64))
        h = h * np.uint64(C2) + np.uint64(1)
    return out


def bloom_pos1(key, k, size):
    h = (key * C1) & M64
    out = []
    for _ in range(k):
        out.append((h >> 24) % size)
        h = (h * C2 + 1) & M64
    return out


def build(text, shared):
    S = parse(shared)
    b = np.frombuffer(text, np.uint8)
    size = S['size']
    bm = np.zeros(S['nb16'] * 8, bool)
    d16 = S['d16']
    if len(d16):
        h = np.unique(h16(b))
        i = np.searchsorted(d16, h); i[i >= len(d16)] = 0
        bm[i[d16[i] == h]] = True
    bits = np.zeros(size, bool)
    # 3-grams: only rare ones (not seen), k=1
    c3 = tag(np.unique(raw(b, 3)), 3)
    r3 = c3[~in_sb(c3, S)]
    for p in bloom_pos(r3, 1, size):
        bits[p] = True
    # 4-grams: drop stop, rare ones k=2, else k=1
    c4 = np.unique(raw(b, 4))
    c4 = c4[~isin_sorted(c4, S['stop4'])]
    t4 = tag(c4, 4)
    rare = ~in_sb(t4, S)
    for p in bloom_pos(t4[rare], 2, size):
        bits[p] = True
    for p in bloom_pos(t4[~rare], 1, size):
        bits[p] = True
    # 6-grams in the mid band
    c6 = np.unique(raw(b, 6))
    c6 = c6[isin_sorted(c6, S['mid6'])]
    for p in bloom_pos(tag(c6, 6), 1, size):
        bits[p] = True
    return np.packbits(bm, bitorder='little').tobytes() + np.packbits(bits, bitorder='little').tobytes()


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
        size = S['size']; off = S['nb16'] * 8
        r = []
        if len(q) >= 16:
            for h in h16(np.frombuffer(q, np.uint8)).tolist():
                j = S['d16map'].get(h)
                if j is not None:
                    r.append(j)
        L = len(q)
        for a in range(L - 2):
            c = int.from_bytes(q[a:a + 3], 'little') | (3 << 56)
            if not in_sb1(c, S):
                r.extend(off + p for p in bloom_pos1(c, 1, size))
        for a in range(L - 3):
            c = int.from_bytes(q[a:a + 4], 'little')
            if c in S['stop4set']:
                continue
            t = c | (4 << 56)
            kk = 1 if in_sb1(t, S) else 2
            r.extend(off + p for p in bloom_pos1(t, kk, size))
        for a in range(L - 5):
            c = int.from_bytes(q[a:a + 6], 'little')
            if c in S['mid6set']:
                r.extend(off + p for p in bloom_pos1(c | (6 << 56), 1, size))
        r = tuple(dict.fromkeys(r))
        _C[k] = r
    return r


def may_contain(summary, query, shared):
    s = summary
    for p in qkeys(query, shared):
        if not (s[p >> 3] >> (p & 7)) & 1:
            return False
    return True
