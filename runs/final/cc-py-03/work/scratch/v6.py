"""Partition summary: learned co-occurrence groups of frequent n-grams + Bloom filter of rare n-grams.

train() estimates the document frequency (DF) of every n-gram (several lengths n) on a sample of
partitions. Grams with DF in [lo, hi) are "listed": train() groups them, greedily along a MinHash
order of their presence vectors, so that grams that occur in the same partitions share one bit.
Grams with DF >= hi are a stop-list. build() sets the bit of every group with a gram in the
partition, codes the group bits block by block (raw or Elias-Fano of the minority value), and fills
the rest of the budget with a Bloom filter of the unlisted (rare) grams. may_contain() returns False
only if some gram of the query maps to a clear group bit or a clear Bloom bit.
Grams are identified by 32-bit fingerprints; build and may_contain map them identically, so a
fingerprint collision only merges features and never makes an answer unsound.
"""
import math
import zlib

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 8
MASK = (1 << 64) - 1
P = 0x100000001B3 * 0x9E3779B1 | 1
STOP = 0xFFFFFFFF

# n -> (lo, hi, bloom_k): grams with DF in [lo, hi) are grouped, DF >= hi ignored, the rest go to
# the Bloom filter with bloom_k hashes (0: ignored)
FAMS = {4: (0.05, 0.99, 1), 5: (0.6, 0.99, 0), 8: (0.6, 0.95, 0), 12: (0.8, 0.99, 0)}
BLOCK_EDGES = (0.01, 0.03, 0.07, 0.15, 0.3, 0.5, 0.7, 0.85, 0.93, 0.97, 0.99)
SEED = 12345
GBITS = 40000  # target size of the group bits (estimated on the sample)
ITERS = 7
KMAX = 4
SEPARATE = True
MIN_BLOOM = 0

POW = [pow(P, j, 1 << 64) for j in range(64)]


def mix(z):
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def np_mix(z):
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def np_hashes(buf, n):
    w = len(buf) - n + 1
    if w <= 0:
        return np.zeros(0, np.uint64)
    h = np.full(w, np.uint64(n * 0x9E3779B97F4A7C15 & MASK), dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n):
            h += buf[j:j + w].astype(np.uint64) * np.uint64(POW[j])
        return np_mix(h)


def py_hash(gram):
    n = len(gram)
    h = n * 0x9E3779B97F4A7C15 & MASK
    for j, c in enumerate(gram):
        h += c * POW[j]
    return mix(h & MASK)


# ---------------------------------------------------------------- shared format
def pack_shared(fams, blocks):
    """fams: list of (n, fp sorted uint32, gid uint32); blocks: group-index boundaries (ngroups last)."""
    head = [len(fams), len(blocks)] + list(blocks)
    body = []
    for n, fp, gid in fams:
        head += [n, len(fp)]
        d = np.diff(fp.astype(np.int64), prepend=0).astype("<u4")
        body.append(d.tobytes())
        body.append(gid.astype("<u4").tobytes())
    raw = np.array(head, dtype="<u4").tobytes() + b"".join(body)
    return zlib.compress(raw, 9)


_SH = {}


def unpack_shared(shared):
    S = _SH.get(shared)
    if S is not None:
        return S
    if not shared:
        S = dict(fams={}, blocks=[0], ng=0, dicts={})
        _SH[shared] = S
        return S
    raw = zlib.decompress(shared)
    a = np.frombuffer(raw, "<u4")
    nf, nb = int(a[0]), int(a[1])
    blocks = a[2:2 + nb].tolist()
    pos = 2 + nb
    metas = []
    for _ in range(nf):
        metas.append((int(a[pos]), int(a[pos + 1])))
        pos += 2
    fams = {}
    for n, cnt in metas:
        fp = np.cumsum(a[pos:pos + cnt], dtype=np.uint64).astype(np.uint32)
        pos += cnt
        gid = a[pos:pos + cnt].astype(np.uint32)
        pos += cnt
        fams[n] = (fp, gid)
    S = dict(fams=fams, blocks=blocks, ng=blocks[-1] if blocks else 0, dicts={})
    _SH[shared] = S
    return S


def _fam_dict(S, n):
    d = S["dicts"].get(n)
    if d is None:
        fp, gid = S["fams"].get(n, (np.zeros(0, np.uint32), np.zeros(0, np.uint32)))
        d = S["dicts"][n] = dict(zip(fp.tolist(), gid.tolist()))
    return d


# ---------------------------------------------------------------- train
def train(partitions) -> bytes:
    fams = sorted(FAMS)
    acc = {n: [] for n in fams}
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        buf = np.frombuffer(text, dtype=np.uint8)
        for n in fams:
            acc[n].append(np.unique((np_hashes(buf, n) >> np.uint64(32)).astype(np.uint32)))
    ns = len(acc[fams[0]])
    if ns == 0:
        return b""
    listed = []  # (n, fp array, df array)
    stops = {}
    for n in fams:
        lo, hi, _ = FAMS[n]
        fp, cnt = np.unique(np.concatenate(acc[n]), return_counts=True)
        df = cnt / ns
        sel = (df >= lo) & (df < hi)
        listed.append((n, fp[sel], df[sel]))
        stops[n] = fp[df >= hi]
    # presence matrix of listed grams over sampled partitions
    tot = sum(len(f) for _, f, _ in listed)
    M = np.zeros((tot, ns), dtype=bool)
    off = 0
    for (n, fp, df) in listed:
        for j, u in enumerate(acc[n]):
            k = np.searchsorted(fp, u)
            k[k >= len(fp)] = 0
            hit = fp[k] == u
            M[off + k[hit], j] = True
        acc[n] = None
        off += len(fp)
    # MinHash order
    rng = np.random.default_rng(SEED)
    keys = []
    for _ in range(2):
        perm = rng.permutation(ns)
        keys.append(np.argmax(M[:, perm], axis=1))
    order = np.lexsort((keys[1], keys[0]))
    rows = [M[i] for i in order.tolist()]

    famof = np.concatenate([np.full(len(f), n) for n, f, _ in listed]).tolist()
    fams_o = [famof[i] for i in order.tolist()]

    def greedy(T):
        gid = np.empty(tot, dtype=np.int64)
        dens = []
        cur = {}
        limit = T * ns
        for i, row, f in zip(order.tolist(), rows, fams_o):
            st = cur.get(f) if SEPARATE else cur.get(0)
            if st is not None:
                nu = st[0] | row
                c = int(np.count_nonzero(nu))
                if c <= limit:
                    st[0] = nu
                    st[1] = c
                    gid[i] = st[2]
                    continue
                dens[st[2]] = st[1] / ns
            g = len(dens)
            dens.append(0.0)
            c = int(np.count_nonzero(row))
            cur[f if SEPARATE else 0] = [row.copy(), c, g]
            gid[i] = g
        for st in cur.values():
            dens[st[2]] = st[1] / ns
        return gid, np.array(dens)

    def cost(d):
        d = np.clip(d, 1e-4, 1 - 1e-4)
        return float((-(d * np.log2(d) + (1 - d) * np.log2(1 - d))).sum() * 1.08)

    lo_t, hi_t = 0.15, 0.95
    best = None
    for _ in range(ITERS):
        T = (lo_t + hi_t) / 2
        gid, dens = greedy(T)
        c = cost(dens)
        if c > GBITS:
            lo_t = T
        else:
            hi_t = T
            best = (gid, dens)
    if best is None:
        best = greedy(hi_t)
    gid, dens = best
    ng = len(dens)
    # renumber groups by density, blocks by density edges
    rank = np.argsort(dens, kind="stable")
    newid = np.empty(ng, np.int64)
    newid[rank] = np.arange(ng)
    sd = dens[rank]
    blocks = [int(np.searchsorted(sd, e)) for e in BLOCK_EDGES] + [ng]
    blocks = sorted(set(b for b in blocks if b > 0))
    gid = newid[gid]
    out = []
    off = 0
    for (n, fp, df) in listed:
        g_n = gid[off:off + len(fp)]
        off += len(fp)
        allfp = np.concatenate([fp, stops[n]])
        allg = np.concatenate([g_n, np.full(len(stops[n]), STOP)])
        o = np.argsort(allfp, kind="stable")
        out.append((n, allfp[o], allg[o].astype(np.uint32)))
    return pack_shared(out, blocks)


# ---------------------------------------------------------------- Elias-Fano
def ef_params(k, N):
    if k == 0:
        return 0, 0
    r = max(0, int(math.floor(math.log2(N / k)))) if N > k else 0
    hb = k + (N >> r) + 1
    return r, hb


def ef_encode(pos, N, bits):
    k = len(pos)
    r, hb = ef_params(k, N)
    if k == 0:
        return
    pos = pos.astype(np.int64)
    if r:
        low = pos & ((1 << r) - 1)
        bits.append(((low[:, None] >> np.arange(r)) & 1).astype(np.uint8).ravel())
    hi = np.zeros(hb, np.uint8)
    hi[(pos >> r) + np.arange(k)] = 1
    bits.append(hi)


def ef_decode(bitarr, off, k, N):
    r, hb = ef_params(k, N)
    if k == 0:
        return np.zeros(0, np.int64), off
    if r:
        lb = bitarr[off:off + k * r].reshape(k, r).astype(np.int64)
        low = (lb << np.arange(r)).sum(1)
        off += k * r
    else:
        low = 0
    hi = bitarr[off:off + hb]
    off += hb
    ones = np.flatnonzero(hi)[:k]
    return ((ones - np.arange(k)) << r) | low, off


def _varint(x):
    o = bytearray()
    while True:
        b = x & 0x7F
        x >>= 7
        if x:
            o.append(b | 0x80)
        else:
            o.append(b)
            return bytes(o)


# ---------------------------------------------------------------- build
def budget(shared):
    return BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)


def build(text: bytes, shared: bytes) -> bytes:
    S = unpack_shared(shared)
    buf = np.frombuffer(text, dtype=np.uint8)
    gbits = np.zeros(S["ng"], bool)
    bloom_h = []
    for n in sorted(FAMS):
        h = np.unique(np_hashes(buf, n))
        if len(h) == 0:
            continue
        fp = (h >> np.uint64(32)).astype(np.uint32)
        lfp, lg = S["fams"].get(n, (np.zeros(0, np.uint32), np.zeros(0, np.uint32)))
        if len(lfp):
            j = np.searchsorted(lfp, fp)
            j[j >= len(lfp)] = 0
            found = lfp[j] == fp
            g = lg[j[found]]
            gbits[g[g != STOP].astype(np.int64)] = True
        else:
            found = np.zeros(len(fp), bool)
        k = FAMS[n][2]
        if k:
            bloom_h.append((h[~found], k))
    blocks = []
    b0 = 0
    for b1 in S["blocks"]:
        blk = gbits[b0:b1]
        N = b1 - b0
        b0 = b1
        ones = np.flatnonzero(blk)
        inv = len(ones) * 2 > N
        if inv:
            ones = np.flatnonzero(~blk)
        r, hb = ef_params(len(ones), N)
        raw = N <= len(ones) * r + hb
        size = N if raw else (len(ones) * r + hb if len(ones) else 0)
        blocks.append([len(ones) * 4 + int(inv) * 2 + int(raw), size, blk, ones, N])
    total = budget(shared)
    while True:
        nbits = sum(b[1] for b in blocks)
        head = b"".join(_varint(b[0]) for b in blocks)
        if len(head) + (nbits + 7) // 8 <= total - MIN_BLOOM:
            break
        big = max(blocks, key=lambda b: b[1])
        big[0], big[1] = 2, 0  # whole block marked present
    bits = []
    for c, size, blk, ones, N in blocks:
        if size == 0:
            continue
        if c & 1:
            bits.append(blk.astype(np.uint8))
        else:
            ef_encode(ones, N, bits)
    xb = np.packbits(np.concatenate(bits), bitorder="little").tobytes() if bits else b""
    rest = budget(shared) - len(head) - len(xb)
    out = bytearray(head + xb)
    m = (rest - 1) * 8
    if m > 0:
        hs = np.unique(np.concatenate([hh for hh, _ in bloom_h])) if bloom_h else np.zeros(0, np.uint64)
        K = int(min(KMAX, max(1, round(m / max(len(hs), 1) * 0.6931))))
        bl = np.zeros(m, bool)
        a = hs & np.uint64(0xFFFFFFFF)
        b = (hs >> np.uint64(32)) | np.uint64(1)
        for i in range(K):
            bl[((a + np.uint64(i) * b) % np.uint64(m)).astype(np.int64)] = True
        out.append(K)
        out += np.packbits(bl, bitorder="little").tobytes()
    return bytes(out)


# ---------------------------------------------------------------- query
_QC = {}
_SC = {}


def _decode_summary(summary, S):
    pos = 0
    counts = []
    for _ in S["blocks"]:
        x = 0
        sh = 0
        while True:
            b = summary[pos]
            pos += 1
            x |= (b & 0x7F) << sh
            sh += 7
            if not b & 0x80:
                break
        counts.append(x)
    nbits = 0
    b0 = 0
    for c, b1 in zip(counts, S["blocks"]):
        N = b1 - b0
        b0 = b1
        if c & 1:
            nbits += N
        else:
            r, hb = ef_params(c >> 2, N)
            nbits += (c >> 2) * r + hb if c >> 2 else 0
    xbytes = (nbits + 7) // 8
    bitarr = np.unpackbits(np.frombuffer(summary, np.uint8, xbytes, pos), bitorder="little")
    gb = np.zeros(S["ng"], bool)
    off = 0
    b0 = 0
    for c, b1 in zip(counts, S["blocks"]):
        N = b1 - b0
        k, inv, raw = c >> 2, c >> 1 & 1, c & 1
        if raw:
            gb[b0:b1] = bitarr[off:off + N].astype(bool)
            off += N
        else:
            ones, off = ef_decode(bitarr, off, k, N)
            if inv:
                gb[b0:b1] = True
                gb[b0 + ones] = False
            else:
                gb[b0 + ones] = True
        b0 = b1
    bstart = pos + xbytes
    m = (len(summary) - bstart - 1) * 8
    K = summary[bstart] if m > 0 else 0
    return np.packbits(gb, bitorder="little").tobytes(), bstart + 1, m, range(K)


def _query_info(query, S):
    ex = set()
    bl = set()
    for n in sorted(FAMS):
        if len(query) < n:
            continue
        d = _fam_dict(S, n)
        k = FAMS[n][2]
        for i in range(len(query) - n + 1):
            h = py_hash(query[i:i + n])
            g = d.get(h >> 32)
            if g is None:
                if k:
                    bl.add((h & 0xFFFFFFFF, (h >> 32) | 1))
            elif g != STOP:
                ex.add(g)
    # low group ids = low density = most likely to prune: check first
    return [(g >> 3, 1 << (g & 7)) for g in sorted(ex)], sorted(bl)


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    S = _SH.get(shared) or unpack_shared(shared)
    qi = _QC.get(query)
    if qi is None:
        qi = _QC[query] = _query_info(query, S)
    si = _SC.get(summary)
    if si is None:
        si = _SC[summary] = _decode_summary(summary, S)
    gb, bstart, m, ks = si
    if m > 0:
        for a, b in qi[1]:
            for t in ks:
                p = (a + t * b) % m
                if not summary[bstart + (p >> 3)] >> (p & 7) & 1:
                    return False
    for i, mk in qi[0]:
        if not gb[i] & mk:
            return False
    return True
