"""Partition summary for substring search.

Shared (learned by train): a dictionary of frequent n-grams, n = 4..8, closed under taking the
two (n-1)-gram children.  Per partition:
  * exact presence of every dictionary gram, coded hierarchically: an n-gram's bit is stored only
    when both of its children are present (otherwise it is known absent), Rice-coded per band of
    entries with similar conditional absence probability;
  * a Bloom filter over the partition's 4-grams that are not in the dictionary.
may_contain returns False if any dictionary gram of the query is absent or any other 4-gram of the
query misses the Bloom filter.
"""
import math
import zlib

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
LENS = (4, 5, 6, 7, 8)
THETA = {3: 0.6, 4: 0.6, 5: 0.6, 6: 0.6, 7: 0.6, 8: 0.6}
BLOOM_LENS = (4,)
# non-dictionary 4-grams are split into classes by document frequency; class 0 = not listed (rarest)
CLASS_EDGES = (0.03, 0.1, 0.3)
CLASS_FRAC = (0.5, 0.3, 0.15, 0.05)
BAND_EDGES = (0.0, 0.01, 0.03, 0.07, 0.15, 0.3, 0.5, 0.7, 0.85, 0.93, 0.98, 1.01)
CONST = 0x9E3779B97F4A7C15
CONST2 = 0xC2B2AE3D27D4EB4F
M64 = (1 << 64) - 1
UNKNOWN = (1 << 23) - 1


def codes_of(buf, n):
    if isinstance(buf, (bytes, bytearray)):
        buf = np.frombuffer(buf, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return c


def _merge(lst):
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


# ---------------------------------------------------------------- dictionary structure

def _children(levels):
    """For each level n > first: index of the left and right (n-1)-gram children in level n-1."""
    kids = [None]
    for li in range(1, len(levels)):
        n = LENS[li]
        prev = levels[li - 1]
        cur = levels[li]
        mask = np.uint64((1 << (8 * (n - 1))) - 1)
        out = []
        for child in (cur & mask, cur >> np.uint64(8)):
            at = np.searchsorted(prev, child)
            ok = at < len(prev)
            ok[ok] = prev[at[ok]] == child[ok]
            out.append(np.where(ok, at, len(prev)))
        kids.append(tuple(out))
    return kids


def select_levels(dfs):
    """dfs: list per level of (codes sorted, df).  Returns closed sorted code arrays."""
    levels = []
    for li, n in enumerate(LENS):
        g, p = dfs[li]
        keep = g[p >= THETA[n]]
        levels.append(np.sort(keep))
    return levels


def presence(levels, buf):
    """Presence of each dictionary gram, with a trailing True sentinel for unknown children."""
    return [np.r_[np.isin(lv, np.unique(codes_of(buf, n)), assume_unique=True), True] for lv, n in zip(levels, LENS)]


def band_of(pa):
    return np.searchsorted(np.array(BAND_EDGES), pa, side="right") - 1


def cond_stats_init(levels):
    return [(np.zeros(len(lv)), np.zeros(len(lv))) for lv in levels]


def cond_stats_add(stats, levels, kids, buf):
    pres = presence(levels, buf)
    for li in range(len(levels)):
        cand = np.ones(len(levels[li]), bool) if li == 0 else pres[li - 1][kids[li][0]] & pres[li - 1][kids[li][1]]
        stats[li][0][:] += cand
        stats[li][1][:] += cand & ~pres[li][:-1]


def class_lists(dfs, levels):
    g, p = dfs[LENS.index(4)]
    lists = []
    edges = tuple(CLASS_EDGES) + (THETA[4],)
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = g[(p >= lo) & (p < hi)]
        sel = sel[~np.isin(sel, levels[LENS.index(4)])]
        lists.append(np.sort(sel))
    return lists


def make_shared(levels, stats, classes):
    out = bytearray()
    out += len(classes).to_bytes(1, "little")
    for cl in classes:
        out += len(cl).to_bytes(4, "little")
        out += cl.astype("<u4").tobytes()
    out += len(levels).to_bytes(1, "little")
    for li, n in enumerate(LENS[:len(levels)]):
        nc, na = stats[li]
        pa = (na + 0.5) / (nc + 1.0)
        bands = band_of(pa).astype(np.uint8)
        out += len(levels[li]).to_bytes(4, "little")
        out += levels[li].astype("<u8").view(np.uint8).reshape(-1, 8)[:, :n].tobytes()
        out += bands.tobytes()
    return zlib.compress(bytes(out), 9)


def train(partitions) -> bytes:
    # phase A (sampled partitions of the first half): document frequencies
    # phase B (sampled partitions of the second half): conditional absence rates for banding
    per_len = {n: [] for n in LENS}
    count = 0
    levels = kids = stats = None
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        buf = np.frombuffer(text, dtype=np.uint8)
        if i < PARTITIONS // 2:
            count += 1
            for n in LENS:
                per_len[n].append(np.unique(codes_of(buf, n)))
            if count % 40 == 0:
                for n in LENS:
                    per_len[n] = [_merge(per_len[n])]
            continue
        if levels is None:
            dfs = []
            for n in LENS:
                g, c = _merge(per_len[n])
                dfs.append((g, c / count))
                per_len[n] = None
            levels = select_levels(dfs)
            classes = class_lists(dfs, levels)
            kids = _children(levels)
            stats = cond_stats_init(levels)
        cond_stats_add(stats, levels, kids, buf)
    return make_shared(levels, stats, classes)


# ---------------------------------------------------------------- shared parsing

_SHARED = {}


def _parse(shared):
    got = _SHARED.get(shared)
    if got is not None:
        return got
    raw = zlib.decompress(shared)
    ncl = raw[0]
    pos = 1
    classes = []
    for _ in range(ncl):
        cnt = int.from_bytes(raw[pos:pos + 4], "little"); pos += 4
        classes.append(np.frombuffer(raw, dtype="<u4", count=cnt, offset=pos).astype(np.uint64)); pos += 4 * cnt
    nl = raw[pos]
    pos += 1
    levels, bands = [], []
    for li in range(nl):
        n = LENS[li]
        cnt = int.from_bytes(raw[pos:pos + 4], "little"); pos += 4
        b = np.frombuffer(raw, dtype=np.uint8, count=cnt * n, offset=pos).reshape(cnt, n); pos += cnt * n
        codes = np.zeros(cnt, np.uint64)
        for j in range(n):
            codes |= b[:, j].astype(np.uint64) << np.uint64(8 * j)
        levels.append(codes)
        bands.append(np.frombuffer(raw, dtype=np.uint8, count=cnt, offset=pos).astype(np.int64)); pos += cnt
    kids = _children(levels)
    nbands = len(BAND_EDGES) - 1
    members = [[np.flatnonzero(bands[li] == b) for b in range(nbands)] for li in range(nl)]
    offsets = np.cumsum([0] + [len(lv) for lv in levels])
    info = {"levels": levels, "kids": kids, "members": members, "offsets": offsets,
            "total": int(offsets[-1]), "lookup": None, "classes": classes, "classmap": None}
    _SHARED[shared] = info
    return info


def _classmap(info):
    if info["classmap"] is None:
        d = {}
        for ci, cl in enumerate(info["classes"]):
            for c in cl.tolist():
                d[c] = ci + 1
        info["classmap"] = d
    return info["classmap"]


def _lookup(info):
    if info["lookup"] is None:
        d = {}
        for li, lv in enumerate(info["levels"]):
            n = LENS[li]
            off = int(info["offsets"][li])
            for j, c in enumerate(lv.tolist()):
                d[c.to_bytes(n, "little")] = off + j
        info["lookup"] = d
    return info["lookup"]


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


# ---------------------------------------------------------------- build

def build(text: bytes, shared: bytes) -> bytes:
    budget = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    info = _parse(shared)
    buf = np.frombuffer(text, dtype=np.uint8)
    levels = info["levels"]
    nl = len(levels)
    nbands = len(BAND_EDGES) - 1
    grams = {n: np.unique(codes_of(buf, n)) for n in LENS[:nl]}
    pres = [np.r_[np.isin(lv, grams[n], assume_unique=True), True] for lv, n in zip(levels, LENS)]
    header = bytearray()
    chunks = []
    for li in range(nl):
        if li == 0:
            cand = np.ones(len(levels[0]), bool)
        else:
            left, right = info["kids"][li]
            cand = pres[li - 1][left] & pres[li - 1][right]
        for b in range(nbands):
            mem = info["members"][li][b]
            mem = mem[cand[mem]]  # candidates in this band, in index order
            p = pres[li][mem]
            npres = int(p.sum())
            if npres <= len(p) - npres:
                mode, idx = 0, np.flatnonzero(p)
            else:
                mode, idx = 1, np.flatnonzero(~p)
            gaps = np.diff(np.r_[-1, idx]).astype(np.int64) - 1
            k = _best_k(gaps) if len(gaps) else 0
            chunks.append(_rice_bits(gaps, k) if len(gaps) else np.zeros(0, np.uint8))
            header += (len(idx) | (mode << 23)).to_bytes(3, "little") + bytes([k])
    c4 = grams[4]
    c4 = c4[~np.isin(c4, levels[LENS.index(4)], assume_unique=True)]
    cls = np.zeros(len(c4), np.int64)
    for ci, cl in enumerate(info["classes"]):
        cls[np.isin(c4, cl, assume_unique=True)] = ci + 1
    nbits = sum(len(c) for c in chunks)
    # drop the last bands (longest grams) if the exact part leaves too little room
    last = len(chunks) - 1
    while last >= 0 and len(header) + 3 + (nbits + 7) // 8 > budget - 256:
        nbits -= len(chunks[last])
        chunks[last] = np.zeros(0, np.uint8)
        header[4 * last:4 * last + 4] = UNKNOWN.to_bytes(3, "little") + bytes([0])
        last -= 1
    exact = np.packbits(np.concatenate(chunks), bitorder="little").tobytes()
    ncls = len(info["classes"]) + 1
    room = budget - len(header) - 2 - ncls - len(exact)
    sizes = [int(room * f) for f in CLASS_FRAC]
    sizes[0] += room - sum(sizes)
    out = [bytes(header), len(exact).to_bytes(2, "little")]
    sections = []
    nks = []
    for ci in range(ncls):
        m = sizes[ci] * 8
        items = c4[cls == ci]
        nk = max(1, min(8, int(round(m / max(len(items), 1) * math.log(2)))))
        bloom = np.zeros(m, dtype=bool)
        if m:
            h = items * np.uint64(CONST2)
            for j in range(nk):
                bloom[((h >> np.uint64(32)) % np.uint64(m)).astype(np.int64)] = True
                h = h * np.uint64(CONST2) + np.uint64(j + 1)
        nks.append(nk)
        sections.append(np.packbits(bloom, bitorder="little").tobytes())
    return b"".join(out) + bytes(nks) + exact + b"".join(sections)


# ---------------------------------------------------------------- query side

_DEC = {}
_Q = {}


def _decode(summary, info):
    levels = info["levels"]
    nl = len(levels)
    nbands = len(BAND_EDGES) - 1
    hlen = 4 * nl * nbands
    ncls = len(info["classes"]) + 1
    budget = len(summary)
    elen = int.from_bytes(summary[hlen:hlen + 2], "little")
    nks = list(summary[hlen + 2:hlen + 2 + ncls])
    start = hlen + 2 + ncls
    ebits = np.unpackbits(np.frombuffer(summary, dtype=np.uint8, count=elen, offset=start), bitorder="little")
    pos = 0
    pres = []
    h = 0
    for li in range(nl):
        size = len(levels[li])
        if li == 0:
            cand = np.ones(size, bool)
        else:
            left, right = info["kids"][li]
            cand = pres[li - 1][left] & pres[li - 1][right]
        p = np.r_[cand, True]  # candidates default to present; non-candidates are known absent
        for b in range(nbands):
            v = int.from_bytes(summary[4 * h:4 * h + 3], "little")
            k = summary[4 * h + 3]
            h += 1
            if v == UNKNOWN:
                continue
            cnt = v & UNKNOWN
            mode = v >> 23
            mem = info["members"][li][b]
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
            if mode == 0:  # idx lists the present ones
                p[mem] = False
                p[mem[idx]] = True
            else:
                p[mem[idx]] = False
        pres.append(p)
    absent = ~np.concatenate([p[:-1] for p in pres])
    room = len(summary) - start - elen
    sizes = [int(room * f) for f in CLASS_FRAC]
    sizes[0] += room - sum(sizes)
    secs = []
    p0 = start + elen
    for ci in range(ncls):
        secs.append((summary[p0:p0 + sizes[ci]], sizes[ci] * 8, nks[ci]))
        p0 += sizes[ci]
    return np.packbits(absent, bitorder="little").tobytes(), secs


def _query_info(query, info):
    lk = _lookup(info)
    nl = len(info["levels"])
    idxs, codes = [], []
    for n in LENS[:nl]:
        for i in range(len(query) - n + 1):
            j = lk.get(query[i:i + n])
            if j is not None:
                idxs.append(j)
    cm = _classmap(info)
    for i in range(len(query) - 3):
        if lk.get(query[i:i + 4]) is None:
            c = int.from_bytes(query[i:i + 4], "little")
            codes.append((cm.get(c, 0), c))
    codes.sort()  # rarest class first
    idxs.reverse()  # longest grams first: the most selective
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
