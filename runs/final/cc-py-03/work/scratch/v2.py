"""Partition summary: exact (Elias-Fano coded) presence bits for learned frequent n-grams + Bloom filter.

train() learns per n-gram length the document frequency (DF) of every gram on a sample of partitions,
and assigns each frequent gram a mode by its DF band: skip, Bloom insertion, or an exact presence bit.
Grams not listed get the family's default mode. build() codes the exact bits per band group with
Elias-Fano (minority value), and fills the rest of the budget with a Bloom filter.
may_contain() returns False only if an exact bit or a Bloom bit proves some gram of the query absent.
Grams are mapped to 32-bit fingerprints; build and may_contain map identically, so collisions only
merge features (never unsound).
"""
import math
import zlib

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 8
MASK = (1 << 64) - 1
P = 0x100000001B3 * 0x9E3779B1 | 1

# CONFIG[n] = (default_mode, [(lo, hi, mode), ...]) ; DF in [lo, hi) gets mode; mode: None | ('b', k) | 'x'
CONFIG = {
 4: (('b', 1), [(0.401, 0.901, 'x'), (0.991, 2.0, None)]),
 5: (None, [(0.601, 0.801, 'x'), (0.901, 0.951, 'x')]),
 8: (None, [(0.601, 0.901, 'x')]),
 12: (None, [(0.801, 0.991, 'x')]),
}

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
# shared = zlib( header | arrays ).  For each family n (sorted): one sorted fp32 array per (mode) group.
# Groups: list of (n, kind, k_or_band, array). kind 0=skip, 1=bloom(k), 2=exact(band).


def pack_shared(groups):
    head = [len(groups)]
    body = []
    for n, kind, arg, arr in groups:
        arr = np.asarray(arr, dtype=np.uint32)
        head += [n, kind, arg, len(arr)]
        d = np.diff(arr.astype(np.int64), prepend=0).astype(np.uint32)
        body.append(d.astype("<u4").tobytes())
    raw = np.array(head, dtype="<u4").tobytes() + b"".join(body)
    return zlib.compress(raw, 9)


_SH = {}


def unpack_shared(shared):
    if shared in _SH:
        return _SH[shared]
    raw = zlib.decompress(shared)
    g = int(np.frombuffer(raw[:4], "<u4")[0])
    head = np.frombuffer(raw[4:4 + 16 * g], "<u4").reshape(g, 4)
    off = 4 + 16 * g
    groups = []
    for n, kind, arg, cnt in head.tolist():
        d = np.frombuffer(raw[off:off + 4 * cnt], "<u4")
        off += 4 * cnt
        groups.append((n, kind, arg, np.cumsum(d, dtype=np.uint64).astype(np.uint32)))
    # per family lookup: merged sorted fp array and group id
    fam = {}
    for gi, (n, kind, arg, arr) in enumerate(groups):
        fam.setdefault(n, []).append((gi, arr))
    look = {}
    for n, lst in fam.items():
        arrs = np.concatenate([a for _, a in lst]) if lst else np.zeros(0, np.uint32)
        gids = np.concatenate([np.full(len(a), gi, np.int32) for gi, a in lst]) if lst else np.zeros(0, np.int32)
        order = np.argsort(arrs, kind="stable")
        look[n] = (arrs[order], gids[order])
    # exact groups: global index offsets
    xoff = {}
    tot = 0
    for gi, (n, kind, arg, arr) in enumerate(groups):
        if kind == 2:
            xoff[gi] = tot
            tot += len(arr)
    pyl = {}
    res = dict(groups=groups, look=look, xoff=xoff, nx=tot, pyl=pyl)
    _SH[shared] = res
    return res


def default_mode(n):
    return CONFIG[n][0]


def mode_tuple(m):
    if m is None:
        return (0, 0)
    if m == "x":
        return (2, 0)
    return (1, m[1])


# ---------------------------------------------------------------- train
def train(partitions) -> bytes:
    fams = sorted(CONFIG)
    acc = {n: [] for n in fams}
    ns = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        ns += 1
        buf = np.frombuffer(text, dtype=np.uint8)
        for n in fams:
            acc[n].append(np.unique((np_hashes(buf, n) >> np.uint64(32)).astype(np.uint32)))
    groups = []
    for n in fams:
        if not acc[n]:
            continue
        fp, cnt = np.unique(np.concatenate(acc[n]), return_counts=True)
        acc[n] = None
        df = cnt / max(ns, 1)
        dflt = mode_tuple(CONFIG[n][0])
        for bi, (lo, hi, m) in enumerate(CONFIG[n][1]):
            mt = mode_tuple(m)
            if mt == dflt:
                continue
            sel = fp[(df >= lo) & (df < hi)]
            if mt[0] == 2:
                groups.append((n, 2, bi, sel))
            else:
                groups.append((n, mt[0], mt[1], sel))
    return pack_shared(groups)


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
        lb = ((low[:, None] >> np.arange(r)) & 1).astype(np.uint8).ravel()
        bits.append(lb)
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


# ---------------------------------------------------------------- build
def budget(shared):
    return BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)


def build(text: bytes, shared: bytes) -> bytes:
    S = unpack_shared(shared)
    groups = S["groups"]
    buf = np.frombuffer(text, dtype=np.uint8)
    xbits = np.zeros(S["nx"], bool)
    bloom_h = []
    for n in sorted(CONFIG):
        h = np.unique(np_hashes(buf, n))
        if len(h) == 0:
            continue
        fp = (h >> np.uint64(32)).astype(np.uint32)
        arrs, gids = S["look"].get(n, (np.zeros(0, np.uint32), np.zeros(0, np.int32)))
        if len(arrs):
            j = np.searchsorted(arrs, fp)
            j[j >= len(arrs)] = 0
            found = arrs[j] == fp
            g = np.where(found, gids[j], -1)
        else:
            g = np.full(len(fp), -1)
        dk, dkk = mode_tuple(CONFIG[n][0])
        # default mode grams
        if dk == 1:
            for _ in range(1):
                bloom_h.append((h[g < 0], dkk))
        for gi in np.unique(g[g >= 0]).tolist():
            gn, kind, arg, arr = groups[gi]
            sel = g == gi
            if kind == 1:
                bloom_h.append((h[sel], arg))
            elif kind == 2:
                idx = np.searchsorted(arr, fp[sel])
                xbits[S["xoff"][gi] + idx] = True
    # exact section
    bits = []
    counts = []
    for gi, (n, kind, arg, arr) in enumerate(groups):
        if kind != 2:
            continue
        N = len(arr)
        o = S["xoff"][gi]
        b = xbits[o:o + N]
        ones = np.flatnonzero(b)
        inv = len(ones) * 2 > N
        if inv:
            ones = np.flatnonzero(~b)
        r, hb = ef_params(len(ones), N)
        raw = N <= len(ones) * r + hb
        counts.append(len(ones) * 4 + int(inv) * 2 + int(raw))
        if raw:
            bits.append(b.astype(np.uint8))
        else:
            ef_encode(ones, N, bits)
    head = b"".join(_varint(c) for c in counts)
    xb = np.packbits(np.concatenate(bits), bitorder="little").tobytes() if bits else b""
    total = budget(shared)
    rest = total - len(head) - len(xb)
    m = rest * 8
    out = bytearray(head + xb)
    if m > 0:
        bl = np.zeros(m, bool)
        for hh, k in bloom_h:
            a = hh & np.uint64(0xFFFFFFFF)
            b = (hh >> np.uint64(32)) | np.uint64(1)
            for i in range(k):
                bl[((a + np.uint64(i) * b) % np.uint64(m)).astype(np.int64)] = True
        out += np.packbits(bl, bitorder="little").tobytes()
    return bytes(out)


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


# ---------------------------------------------------------------- query
_QC = {}
_SC = {}


def _decode_summary(summary, S):
    groups = S["groups"]
    pos = 0
    counts = []
    for gi, (n, kind, arg, arr) in enumerate(groups):
        if kind != 2:
            continue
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
    nbits_x = 0
    ci = 0
    for gi, (n, kind, arg, arr) in enumerate(groups):
        if kind != 2:
            continue
        k, raw = counts[ci] >> 2, counts[ci] & 1
        ci += 1
        if raw:
            nbits_x += len(arr)
        else:
            r, hb = ef_params(k, len(arr))
            nbits_x += k * r + hb if k else 0
    xbytes = (nbits_x + 7) // 8
    bitarr = np.unpackbits(np.frombuffer(summary, np.uint8, xbytes, pos), bitorder="little")
    xb = np.zeros(S["nx"], bool)
    off = 0
    ci = 0
    for gi, (n, kind, arg, arr) in enumerate(groups):
        if kind != 2:
            continue
        k, inv, raw = counts[ci] >> 2, counts[ci] >> 1 & 1, counts[ci] & 1
        ci += 1
        N = len(arr)
        o = S["xoff"][gi]
        if raw:
            xb[o:o + N] = bitarr[off:off + N].astype(bool)
            off += N
            continue
        ones, off = ef_decode(bitarr, off, k, N)
        if inv:
            xb[o:o + N] = True
            xb[o + ones] = False
        else:
            xb[o + ones] = True
    bstart = pos + xbytes
    m = (len(summary) - bstart) * 8
    return np.packbits(xb, bitorder="little").tobytes(), bstart, m


def _query_info(query, S):
    ex = []
    bl = []
    for n in sorted(CONFIG):
        if len(query) < n:
            continue
        arrs, gids = S["look"].get(n, (None, None))
        seen = set()
        for i in range(len(query) - n + 1):
            h = py_hash(query[i:i + n])
            if h in seen:
                continue
            seen.add(h)
            fp = h >> 32
            gi = -1
            if arrs is not None and len(arrs):
                j = int(np.searchsorted(arrs, fp))
                if j < len(arrs) and int(arrs[j]) == fp:
                    gi = int(gids[j])
            if gi < 0:
                kind, arg = mode_tuple(CONFIG[n][0])
                rank = 0.0
            else:
                _, kind, arg, arr = S["groups"][gi]
                rank = 1.0 + gi
            if kind == 0:
                continue
            if kind == 2:
                idx = S["xoff"][gi] + int(np.searchsorted(arr, fp))
                ex.append((rank, idx))
            else:
                a = h & 0xFFFFFFFF
                b = (h >> 32) | 1
                for t in range(arg):
                    bl.append((rank, a + t * b))
    ex.sort()
    bl.sort()
    return [(i >> 3, 1 << (i & 7)) for _, i in ex], [v for _, v in bl]


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    S = _SH.get(shared) or unpack_shared(shared)
    qi = _QC.get(query)
    if qi is None:
        qi = _QC[query] = _query_info(query, S)
    si = _SC.get(summary)
    if si is None:
        si = _SC[summary] = _decode_summary(summary, S)
    xb, bstart, m = si
    for i, mk in qi[0]:
        if not xb[i] & mk:
            return False
    if m:
        for v in qi[1]:
            p = v % m
            if not summary[bstart + (p >> 3)] >> (p & 7) & 1:
                return False
    return True
