"""Partition summary for substring search.

Shared (learned by train): a dictionary of frequent strings organised in levels of lengths
LENS = 4, 5, ..., 16.  Level 0 holds 4-grams by value; every entry of a higher level is identified
by its two children, the previous level's entries at its start and at its end (they overlap, so the
pair determines the string).  Per partition:
  * exact presence of every dictionary entry, coded hierarchically: an entry's bit is stored only
    when both of its children are present (otherwise it is known absent), Rice-coded in bands of
    entries with similar conditional absence rates;
  * Bloom filter sections over the partition's other 4-grams, one per document-frequency class.
may_contain returns False if a dictionary entry inside the query is absent or a non-dictionary
4-gram of the query misses its Bloom section.
"""
import math
import zlib

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 5
LENS = (4, 5, 6, 7, 8, 10, 12, 16)
THETA = (0.6, 0.6, 0.6, 0.6, 0.6, 0.5, 0.5, 0.5)
STAGE = 150  # sampled partitions per training stage (stage A, df of 3..8-grams, takes two)
BAND_EDGES = (0.0, 0.01, 0.03, 0.07, 0.15, 0.3, 0.5, 0.7, 0.85, 0.93, 0.98, 1.01)
TRI_THETA = 0.3  # 3-grams with at least this df are not recorded; rarer ones go to their own Bloom
TRI_FRAC = 0.2  # share of the Bloom room for the 3-gram section
CLASS_EDGES = ()  # df edges splitting non-dictionary 4-grams into Bloom classes
CLASS_FRAC = (1.0,)
CONST = 0x9E3779B97F4A7C15
CONST2 = 0xC2B2AE3D27D4EB4F
M64 = (1 << 64) - 1
UNKNOWN = (1 << 23) - 1
NB = len(BAND_EDGES) - 1


def codes_of(buf, n):
    w = max(len(buf) - n + 1, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return c


def _count(lst):
    """Merge a list of unique-key arrays / (keys, counts) tuples into (keys, counts)."""
    gs, cs = [], []
    for x in lst:
        if isinstance(x, tuple):
            gs.append(x[0]); cs.append(x[1])
        else:
            gs.append(x); cs.append(np.ones(len(x), np.int32))
    if not gs:
        return np.zeros(0, np.uint64), np.zeros(0, np.int32)
    g = np.concatenate(gs); c = np.concatenate(cs)
    order = np.argsort(g, kind="stable")
    g = g[order]; c = c[order]
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    return g[starts], np.add.reduceat(c, starts).astype(np.int32)


def _find(sorted_arr, x):
    """Index of each x in sorted_arr, or -1."""
    if len(sorted_arr) == 0:
        return np.full(len(x), -1, np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, x), len(sorted_arr) - 1)
    return np.where(sorted_arr[at] == x, at, -1)


# ---------------------------------------------------------------- dictionary in a partition

class Dict:
    """level 0: sorted 4-gram codes.  level l > 0: sorted pair keys left * S + right, S = size of l-1."""

    def __init__(self, codes4, pairs):
        self.codes4 = codes4
        self.pairs = pairs  # list of sorted uint64 keys, one per level >= 1
        self.sizes = [len(codes4)] + [len(p) for p in pairs]
        self.kids = [None]
        for l, p in enumerate(pairs, start=1):
            s = np.uint64(self.sizes[l - 1])
            self.kids.append(((p // s).astype(np.int64), (p % s).astype(np.int64)))

    def positions(self, buf, upto=None):
        """Per level, the dictionary index of the entry starting at each position (-1 if none)."""
        out = [_find(self.codes4, codes_of(buf, LENS[0]))]
        for l in range(1, len(LENS) if upto is None else upto):
            prev = out[-1]
            d = LENS[l] - LENS[l - 1]
            left = prev[:len(prev) - d]
            right = prev[d:]
            ok = (left >= 0) & (right >= 0)
            idx = np.full(len(left), -1, np.int64)
            if l <= len(self.pairs) and ok.any():
                key = left[ok].astype(np.uint64) * np.uint64(self.sizes[l - 1]) + right[ok].astype(np.uint64)
                idx[ok] = _find(self.pairs[l - 1], key)
            out.append(idx)
        return out

    def presence(self, buf):
        pres = []
        for l, idx in enumerate(self.positions(buf)):
            p = np.zeros(self.sizes[l] + 1, bool)
            p[idx[idx >= 0]] = True
            p[-1] = True  # sentinel
            pres.append(p)
        return pres

    def candidates(self, pres, l):
        if l == 0:
            return np.ones(self.sizes[0], bool)
        left, right = self.kids[l]
        return pres[l - 1][left] & pres[l - 1][right]


# ---------------------------------------------------------------- training

def train(partitions) -> bytes:
    nl = len(LENS)
    count = 0
    acc = {n: [] for n in (3,) + tuple(LENS[:5])}
    d = None
    stage_seen = 0
    stats = None
    level = 1  # next level to grow
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        buf = np.frombuffer(text, dtype=np.uint8)
        count += 1
        if count <= STAGE * 2:  # stage A: df of 4..8-grams by value
            for n in acc:
                acc[n].append(np.unique(codes_of(buf, n)))
            if count % 40 == 0:
                for n in acc:
                    acc[n] = [_count(acc[n])]
            if count == STAGE * 2:
                d = _select_short(acc, count)
                g3, c3 = _count(acc[3])
                tri = np.sort(g3[c3 / count >= TRI_THETA])
                acc = None
                level = len(d.pairs) + 1
                stage_acc, stage_seen = [], 0
            continue
        if level < nl:  # stage for one long level: count pair keys where both children are known
            pos = d.positions(buf, upto=level)
            prev = pos[level - 1]
            dd = LENS[level] - LENS[level - 1]
            left, right = prev[:len(prev) - dd], prev[dd:]
            ok = (left >= 0) & (right >= 0)
            key = left[ok].astype(np.uint64) * np.uint64(d.sizes[level - 1]) + right[ok].astype(np.uint64)
            stage_acc.append(np.unique(key))
            stage_seen += 1
            if stage_seen % 40 == 0:
                stage_acc = [_count(stage_acc)]
            if stage_seen == STAGE:
                g, c = _count(stage_acc)
                d = Dict(d.codes4, d.pairs + [np.sort(g[c / stage_seen >= THETA[level]])])
                level += 1
                stage_acc, stage_seen = [], 0
            continue
        if stats is None:
            stats = [(np.zeros(s), np.zeros(s)) for s in d.sizes]
        pres = d.presence(buf)
        for l in range(nl):
            cand = d.candidates(pres, l)
            stats[l][0][:] += cand
            stats[l][1][:] += cand & ~pres[l][:-1]
    if d is None:
        d = Dict(np.zeros(0, np.uint64), [])
        tri = np.zeros(0, np.uint64)
    while len(d.sizes) < nl:
        d = Dict(d.codes4, d.pairs + [np.zeros(0, np.uint64)])
    if stats is None:
        stats = [(np.zeros(s), np.zeros(s)) for s in d.sizes]
    return make_shared(d, stats, [], tri)


def _select_short(acc, count):
    """Levels 4..8 by value, closed under children; returned as a Dict."""
    codes4 = None
    pairs = []
    prev_sorted = prev_idx = None
    for l, n in enumerate(LENS[:5]):
        g, c = _count(acc[n])
        keep = np.sort(g[c / count >= THETA[l]])
        if l == 0:
            codes4 = keep
            prev_sorted, prev_idx = keep, np.arange(len(keep))
            continue
        mask = np.uint64((1 << (8 * (n - 1))) - 1)
        ls = _find(prev_sorted, keep & mask)
        rs = _find(prev_sorted, keep >> np.uint64(8))
        ok = (ls >= 0) & (rs >= 0)
        keep = keep[ok]
        key = prev_idx[ls[ok]].astype(np.uint64) * np.uint64(len(prev_sorted)) + prev_idx[rs[ok]].astype(np.uint64)
        order = np.argsort(key)
        keep, key = keep[order], key[order]
        pairs.append(key)
        o2 = np.argsort(keep)
        prev_sorted, prev_idx = keep[o2], o2
    return Dict(codes4, pairs)


def make_shared(d, stats, classes, tri):
    out = bytearray()
    out += len(tri).to_bytes(4, "little") + tri.astype("<u4").tobytes()
    out += len(classes).to_bytes(1, "little")
    for cl in classes:
        out += len(cl).to_bytes(4, "little") + cl.astype("<u4").tobytes()
    out += len(d.sizes).to_bytes(1, "little")
    out += len(d.codes4).to_bytes(4, "little") + d.codes4.astype("<u4").tobytes()
    for l, p in enumerate(d.pairs, start=1):
        s = np.uint64(d.sizes[l - 1])
        left = (p // s).astype(np.int64)
        right = (p % s).astype(np.int64)
        out += len(p).to_bytes(4, "little")
        out += np.diff(np.r_[0, left]).astype("<u4").tobytes() + right.astype("<u4").tobytes()
    for l in range(len(d.sizes)):
        nc, na = stats[l]
        pa = (na + 0.5) / (nc + 1.0)
        out += (np.searchsorted(np.array(BAND_EDGES), pa, side="right") - 1).astype(np.uint8).tobytes()
    return zlib.compress(bytes(out), 9)


# ---------------------------------------------------------------- shared parsing

_SHARED = {}


def _parse(shared):
    got = _SHARED.get(shared)
    if got is not None:
        return got
    raw = zlib.decompress(shared)
    pos = 0
    cnt = int.from_bytes(raw[pos:pos + 4], "little"); pos += 4
    tri = np.frombuffer(raw, "<u4", cnt, pos).astype(np.uint64); pos += 4 * cnt
    ncl = raw[pos]; pos += 1
    classes = []
    for _ in range(ncl):
        cnt = int.from_bytes(raw[pos:pos + 4], "little"); pos += 4
        classes.append(np.frombuffer(raw, "<u4", cnt, pos).astype(np.uint64)); pos += 4 * cnt
    nl = raw[pos]; pos += 1
    cnt = int.from_bytes(raw[pos:pos + 4], "little"); pos += 4
    codes4 = np.frombuffer(raw, "<u4", cnt, pos).astype(np.uint64); pos += 4 * cnt
    sizes = [cnt]
    pairs = []
    for l in range(1, nl):
        cnt = int.from_bytes(raw[pos:pos + 4], "little"); pos += 4
        left = np.cumsum(np.frombuffer(raw, "<u4", cnt, pos).astype(np.uint64)); pos += 4 * cnt
        right = np.frombuffer(raw, "<u4", cnt, pos).astype(np.uint64); pos += 4 * cnt
        pairs.append(left * np.uint64(sizes[-1]) + right)
        sizes.append(cnt)
    bands = []
    for l in range(nl):
        bands.append(np.frombuffer(raw, np.uint8, sizes[l], pos).astype(np.int64)); pos += sizes[l]
    d = Dict(codes4, pairs)
    members = [[np.flatnonzero(bands[l] == b) for b in range(NB)] for l in range(nl)]
    offsets = np.cumsum([0] + d.sizes)
    info = {"d": d, "tri": tri, "triset": frozenset(tri.tolist()), "members": members, "offsets": offsets, "classes": classes,
            "lookup": None, "classmap": None}
    _SHARED[shared] = info
    return info


def _lookups(info):
    if info["lookup"] is None:
        d = info["d"]
        l0 = {c: j for j, c in enumerate(d.codes4.tolist())}
        pl = []
        for l, p in enumerate(d.pairs, start=1):
            s = d.sizes[l - 1]
            pl.append({k: j for j, k in enumerate(p.tolist())})
        cm = {}
        for ci, cl in enumerate(info["classes"]):
            for c in cl.tolist():
                cm[c] = ci + 1
        info["lookup"] = (l0, pl)
        info["classmap"] = cm
    return info["lookup"], info["classmap"]


# ---------------------------------------------------------------- Rice coding

def _rice_bits(gaps, k):
    q = gaps >> k
    u = np.zeros(int(q.sum()) + len(q), dtype=np.uint8)
    u[np.cumsum(q + 1) - 1] = 1
    if k:
        rb = ((gaps[:, None] >> np.arange(k)) & 1).astype(np.uint8).ravel()
        return np.concatenate([u, rb])
    return u


def _best_k(gaps):
    best = (None, 0)
    for k in range(0, 24):
        cost = int((gaps >> k).sum()) + len(gaps) * (1 + k)
        if best[0] is None or cost < best[0]:
            best = (cost, k)
    return best[1]


def _sizes(room, ncls):
    """Bytes of each 4-gram class section, then of the 3-gram section."""
    tri = int(room * TRI_FRAC)
    room -= tri
    sizes = [int(room * f) for f in CLASS_FRAC[:ncls]]
    sizes[0] += room - sum(sizes)
    return sizes + [tri]


# ---------------------------------------------------------------- build

def _header(hdr):
    out = bytearray()
    for e in hdr:
        v = 0 if e is None else 1 + 2 * e[0] + e[1]
        while v >= 128:
            out.append(128 | (v & 127))
            v >>= 7
        out.append(v)
        if e is not None and e[0]:
            out.append(e[2])
    return bytes(out)


def build(text: bytes, shared: bytes) -> bytes:
    budget = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    info = _parse(shared)
    d = info["d"]
    nl = len(d.sizes)
    buf = np.frombuffer(text, dtype=np.uint8)
    pres = d.presence(buf)
    hdr = []
    chunks = []
    for l in range(nl):
        cand = d.candidates(pres, l)
        for b in range(NB):
            mem = info["members"][l][b]
            if not len(mem):
                continue
            mem = mem[cand[mem]]
            p = pres[l][mem]
            npres = int(p.sum())
            if npres <= len(p) - npres:
                mode, idx = 0, np.flatnonzero(p)
            else:
                mode, idx = 1, np.flatnonzero(~p)
            if len(idx):
                gaps = np.diff(np.r_[-1, idx]).astype(np.int64) - 1
                k = _best_k(gaps)
                chunks.append(_rice_bits(gaps, k))
            else:
                k = 0
                chunks.append(np.zeros(0, np.uint8))
            hdr.append((len(idx), mode, k))
    ncls = len(info["classes"]) + 1
    nbits = sum(len(c) for c in chunks)
    header = _header(hdr)
    last = len(chunks) - 1
    while last >= 0 and len(header) + 3 + ncls + (nbits + 7) // 8 > budget - 256:
        nbits -= len(chunks[last])
        chunks[last] = np.zeros(0, np.uint8)
        hdr[last] = None
        header = _header(hdr)
        last -= 1
    exact = np.packbits(np.concatenate(chunks), bitorder="little").tobytes()
    c4 = np.unique(codes_of(buf, 4))
    c4 = c4[_find(d.codes4, c4) < 0]
    cls = np.zeros(len(c4), np.int64)
    for ci, cl in enumerate(info["classes"]):
        cls[_find(cl, c4) >= 0] = ci + 1
    room = budget - len(header) - 2 - (ncls + 1) - len(exact)
    sizes = _sizes(room, ncls)
    c3 = np.unique(codes_of(buf, 3))
    c3 = c3[_find(info["tri"], c3) < 0]
    nks, sections = [], []
    for ci in range(ncls + 1):
        m = sizes[ci] * 8
        items = c4[cls == ci] if ci < ncls else c3 + np.uint64(1 << 40)
        nk = max(1, min(8, int(round(m / max(len(items), 1) * math.log(2)))))
        bloom = np.zeros(m, dtype=bool)
        if m:
            h = items * np.uint64(CONST2)
            for j in range(nk):
                bloom[((h >> np.uint64(32)) % np.uint64(m)).astype(np.int64)] = True
                h = h * np.uint64(CONST2) + np.uint64(j + 1)
        nks.append(nk)
        sections.append(np.packbits(bloom, bitorder="little").tobytes())
    return bytes(header) + len(exact).to_bytes(2, "little") + bytes(nks) + exact + b"".join(sections)


# ---------------------------------------------------------------- query side

_DEC = {}
_Q = {}


def _decode(summary, info):
    d = info["d"]
    nl = len(d.sizes)
    hlen = 0
    hdr = []
    for l in range(nl):
        for b in range(NB):
            if not len(info["members"][l][b]):
                hdr.append(None)
                continue
            v = shift = 0
            while True:
                x = summary[hlen]; hlen += 1
                v |= (x & 127) << shift; shift += 7
                if x < 128:
                    break
            if v == 0:
                hdr.append(UNKNOWN)
                continue
            v -= 1
            cnt, mode = v >> 1, v & 1
            k = 0
            if cnt:
                k = summary[hlen]; hlen += 1
            hdr.append((cnt, mode, k))
    ncls = len(info["classes"]) + 1
    elen = int.from_bytes(summary[hlen:hlen + 2], "little")
    nks = list(summary[hlen + 2:hlen + 3 + ncls])
    start = hlen + 3 + ncls
    ebits = np.unpackbits(np.frombuffer(summary, dtype=np.uint8, count=elen, offset=start), bitorder="little")
    pos = 0
    pres = []
    h = 0
    for l in range(nl):
        cand = d.candidates(pres, l)
        p = np.r_[cand, True]
        for b in range(NB):
            e = hdr[h]
            h += 1
            if e is None or e == UNKNOWN:
                continue
            cnt, mode, k = e
            mem = info["members"][l][b]
            mem = mem[cand[mem]]
            if cnt:
                ones = np.flatnonzero(ebits[pos:])[:cnt]
                q = np.diff(np.r_[-1, ones]) - 1
                pos += int(ones[-1]) + 1
                if k:
                    rb = ebits[pos:pos + cnt * k].reshape(cnt, k).astype(np.int64)
                    q = (q << k) + (rb << np.arange(k)).sum(1)
                    pos += cnt * k
                idx = np.cumsum(q + 1) - 1
            else:
                idx = np.zeros(0, np.int64)
            if mode == 0:
                p[mem] = False
                p[mem[idx]] = True
            else:
                p[mem[idx]] = False
        pres.append(p)
    absent = ~np.concatenate([p[:-1] for p in pres])
    room = len(summary) - start - elen
    sizes = _sizes(room, ncls)
    secs = []
    p0 = start + elen
    for ci in range(ncls + 1):
        secs.append((summary[p0:p0 + sizes[ci]], sizes[ci] * 8, nks[ci]))
        p0 += sizes[ci]
    return np.packbits(absent, bitorder="little").tobytes(), secs


def _query_info(query, info):
    (l0, pl), cm = _lookups(info)
    d = info["d"]
    offsets = info["offsets"]
    idxs, codes = [], []
    cur = []
    for i in range(len(query) - 3):
        c = int.from_bytes(query[i:i + 4], "little")
        j = l0.get(c, -1)
        cur.append(j)
        if j >= 0:
            idxs.append(j)
        else:
            codes.append((cm.get(c, 0), c))
    for l in range(1, len(d.sizes)):
        dd = LENS[l] - LENS[l - 1]
        s = d.sizes[l - 1]
        nxt = []
        for i in range(len(cur) - dd):
            a, b = cur[i], cur[i + dd]
            j = pl[l - 1].get(a * s + b, -1) if a >= 0 and b >= 0 else -1
            nxt.append(j)
            if j >= 0:
                idxs.append(int(offsets[l]) + j)
        cur = nxt
    idxs.reverse()  # longest first
    codes.sort()
    ts = info["triset"]
    tri_sec = len(info["classes"]) + 1
    for i in range(len(query) - 2):
        c = int.from_bytes(query[i:i + 3], "little")
        if c not in ts:
            codes.append((tri_sec, c + (1 << 40)))
    return idxs, codes


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    info = _SHARED.get(shared) or _parse(shared)
    dec = _DEC.get(summary)
    if dec is None:
        dec = _decode(summary, info)
        _DEC[summary] = dec
    absent, secs = dec
    qi = _Q.get(query)
    if qi is None:
        qi = _query_info(query, info)
        _Q[query] = qi
    idxs, codes = qi
    for j in idxs:
        if (absent[j >> 3] >> (j & 7)) & 1:
            return False
    for ci, c in codes:
        bloom, m, nk = secs[ci]
        if not m:
            continue
        h = (c * CONST2) & M64
        for t in range(nk):
            p = (h >> 32) % m
            if not (bloom[p >> 3] >> (p & 7)) & 1:
                return False
            h = (h * CONST2 + t + 1) & M64
    return True
