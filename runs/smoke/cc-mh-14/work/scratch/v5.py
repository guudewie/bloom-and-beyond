import math
import zlib
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 5          # sample every STEP-th partition in train
PHASE_A = 500     # sampled partitions used for document frequencies; the rest for conditional stats
LEVELS = ((4, 0.4), (5, 0.6), (6, 0.7), (8, 0.7))   # (n, df threshold) exact-presence dictionary
CAP = 0.75
CLOSURE = False
STOP = ()        # (n, lo, hi): non-dictionary n-grams with df in [lo, hi) are ignored (never probed)
BLOOM = (4,)      # gram lengths whose non-dictionary grams go into the Bloom filter
EDGES = (0.995, 0.98, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02)
B = 0x9E3779B97F4A7C15 | 1
SALT = 0x5851F42D4C957F2D
M64 = (1 << 64) - 1
M32 = (1 << 32) - 1
F1 = 0xBF58476D1CE4E5B9
F2 = 0x94D049BB133111EB


def all_hashes(data, ns):
    """{n: 64-bit hash of every n-gram} for n in ns"""
    a = np.frombuffer(data, np.uint8).astype(np.uint64)
    out = {}
    s = np.full(len(a), SALT, np.uint64)
    for n in range(1, max(ns) + 1):
        w = len(a) - n + 1
        if w <= 0:
            for m in ns:
                if m >= n:
                    out[m] = np.zeros(0, np.uint64)
            break
        s = s[:w] * np.uint64(B) + a[n - 1:n - 1 + w] + np.uint64(1)
        if n in ns:
            h = s ^ np.uint64(n * F2 & M64)
            h ^= h >> np.uint64(31)
            h *= np.uint64(F1)
            h ^= h >> np.uint64(29)
            out[n] = h
    return out


def py_hash(q):
    s = SALT
    for c in q:
        s = (s * B + c + 1) & M64
    h = s ^ (len(q) * F2 & M64)
    h ^= h >> 31
    h = (h * F1) & M64
    h ^= h >> 29
    return h


# ---------------------------------------------------------------- shared format
def pack_shared(levels, stop=None):
    """levels: list of (n, strings(list of bytes sorted), cls(np.uint8), maj(np.uint8 per class))"""
    stop = np.zeros(0, np.uint32) if stop is None else np.asarray(stop, np.uint32)
    parts = [np.array([len(stop)], "<u4").tobytes(), np.sort(stop).astype("<u4").tobytes(),np.array([len(levels), len(EDGES) + 1], "<u4").tobytes()]
    for n, strs, cls, maj in levels:
        parts.append(np.array([n, len(strs)], "<u4").tobytes())
        parts.append(b"".join(strs))
        parts.append(np.asarray(cls, np.uint8).tobytes())
        parts.append(np.asarray(maj, np.uint8).tobytes())
    return zlib.compress(b"".join(parts), 9)


def unpack_shared(shared):
    raw = zlib.decompress(shared)
    ns_ = int(np.frombuffer(raw[:4], "<u4")[0])
    stop = np.frombuffer(raw[4:4 + 4 * ns_], "<u4")
    raw = raw[4 + 4 * ns_:]
    nl, ncls = np.frombuffer(raw[:8], "<u4")
    off = 8
    levels = []
    for _ in range(nl):
        n, c = (int(x) for x in np.frombuffer(raw[off:off + 8], "<u4"))
        off += 8
        blob = raw[off:off + n * c]; off += n * c
        strs = [blob[i * n:(i + 1) * n] for i in range(c)]
        cls = np.frombuffer(raw[off:off + c], np.uint8); off += c
        maj = np.frombuffer(raw[off:off + ncls], np.uint8); off += ncls
        levels.append((n, strs, cls, maj))
    return levels, stop


class Model:
    """Everything derived from the shared summary."""

    def __init__(self, shared):
        self.levels, self.stop = unpack_shared(shared)
        self.stopset = frozenset(self.stop.tolist())
        self.ncls = len(EDGES) + 1
        self.index = {}      # hash64 -> global index
        self.lv = []         # per level: (n, start, count, cls, maj, parents)
        start = 0
        prev_n, prev_map = None, None
        for n, strs, cls, maj in self.levels:
            hs = [py_hash(s) for s in strs]
            local = {}
            for i, h in enumerate(hs):
                local[h] = i
                self.index[h] = start + i
            parents = []
            if prev_n is not None:
                k = n - prev_n
                for j in range(k + 1):
                    parents.append(np.array([prev_map.get(py_hash(s[j:j + prev_n]), -1) for s in strs], np.int64))
            self.lv.append((n, start, len(strs), np.asarray(cls, np.int64), maj, parents,
                            np.array(hs, dtype=np.uint64)))
            start += len(strs)
            prev_n, prev_map = n, local
        self.D = start
        self.dict_ns = set(n for n, *_ in self.levels)


_MODELS = {}


def model(shared):
    m = _MODELS.get(shared)
    if m is None:
        m = _MODELS[shared] = Model(shared)
    return m


# ---------------------------------------------------------------- train
def train(partitions):
    ns = sorted(set(n for n, _ in LEVELS) | set(BLOOM))
    acc = {n: [] for n, _ in LEVELS}
    first = {n: {} for n, _ in LEVELS}
    cntA = 0
    dict_ready = None
    cand = pres = None
    k = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        k += 1
        if k <= PHASE_A:
            cntA += 1
            hs = all_hashes(text, [n for n, _ in LEVELS])
            for n, _ in LEVELS:
                u, ix = np.unique(hs[n], return_index=True)
                acc[n].append(u)
                # remember a string for candidate grams (cheap: only occasional)
                if k % 5 == 1:
                    first[n][k] = (u, ix, text)
            if k == PHASE_A:
                dict_ready = _make_dict(acc, cntA, text_samples=first)
                acc = None
                cand = np.zeros(dict_ready["D"], np.int64)
                pres = np.zeros(dict_ready["D"], np.int64)
        else:
            _cond_stats(dict_ready, text, cand, pres)
    if dict_ready is None:
        dict_ready = _make_dict(acc, cntA, text_samples=first)
        cand = np.zeros(dict_ready["D"], np.int64)
        pres = np.zeros(dict_ready["D"], np.int64)
    if cand.sum() == 0:
        cand[:] = 1
        pres[:] = 1
    p = pres / np.maximum(cand, 1)
    levels = []
    for li, (n, start, strs) in enumerate(dict_ready["levels"]):
        pl = p[start:start + len(strs)]
        cls = np.searchsorted(-np.array(EDGES), -pl, side="right").astype(np.uint8)
        maj = np.zeros(len(EDGES) + 1, np.uint8)
        for c in range(len(EDGES) + 1):
            sel = cls == c
            if sel.any():
                maj[c] = 1 if pl[sel].mean() > 0.5 else 0
        levels.append((n, strs, cls, maj))
    return pack_shared(levels, dict_ready['stop'])


def _make_dict(acc, cnt, text_samples):
    # hashes with df >= t, closed under parents; recover strings by scanning sample texts
    keep = {}
    stops = []
    for n, t in LEVELS:
        g, c = np.unique(np.concatenate(acc[n]), return_counts=True)
        keep[n] = g[c >= max(1, math.ceil(t * cnt))]
        for sn, lo, hi in STOP:
            if sn == n:
                sel = (c >= lo * cnt) & (c < hi * cnt)
                stops.append((g[sel] >> np.uint64(32)).astype(np.uint32))
    # strings: find in the remembered sample texts (dictionary grams are frequent, so each appears)
    strings = {}
    for n, _ in LEVELS:
        want = keep[n]
        found = {}
        for k, (u, ix, text) in text_samples[n].items():
            m = np.isin(u, want)
            for h, j in zip(u[m].tolist(), ix[m].tolist()):
                if h not in found:
                    found[h] = text[j:j + n]
            if len(found) == len(want):
                break
        strings[n] = found
    levels = []
    prev = None
    start = 0
    for n, _ in LEVELS:
        strs = sorted(strings[n].values())
        if prev is not None:
            pn, pset = prev
            if CLOSURE:
                strs = [s for s in strs if all(s[j:j + pn] in pset for j in range(n - pn + 1))]
        levels.append((n, start, strs))
        start += len(strs)
        prev = (n, set(strs))
    D = start
    hashes = np.array([py_hash(s) for _, _, strs in levels for s in strs], dtype=np.uint64)
    order = np.argsort(hashes)
    stop = np.unique(np.concatenate(stops)) if stops else np.zeros(0, np.uint32)
    return {"stop": stop, "levels": levels, "D": D, "sh": hashes[order], "order": order}


def _cond_stats(d, text, cand, pres):
    present = _present(text, d["sh"], d["order"], d["D"], [n for n, _, _ in d["levels"]])
    # candidates: parents present
    prev = None
    for n, start, strs in d["levels"]:
        sl = slice(start, start + len(strs))
        if prev is None:
            cand[sl] += 1
        else:
            if "par" not in d:
                d["par"] = {}
            if n not in d["par"]:
                pn, pstart, pstrs = prev
                pidx = {s: i for i, s in enumerate(pstrs)}
                d["par"][n] = [np.array([pidx.get(s[j:j + pn], -1) for s in strs], np.int64) for j in range(n - pn + 1)]
            c = np.ones(len(strs), bool)
            pv = np.append(present[prev[1]:prev[1] + len(prev[2])], True)
            for pa in d["par"][n]:
                c &= pv[pa]
            cand[sl] += c
        prev = (n, start, strs)
    pres += present


def _present(text, sh, order, D, ns):
    present = np.zeros(D, bool)
    hs = all_hashes(text, ns)
    for n in ns:
        h = hs[n]
        if D == 0 or len(h) == 0:
            continue
        at = np.minimum(np.searchsorted(sh, h), D - 1)
        hit = sh[at] == h
        present[order[at[hit]]] = True
    return present


# ---------------------------------------------------------------- rice coding
def rice_k(nc, m):
    if m == 0:
        return 0
    return max(0, int(math.floor(math.log2(max(nc / m * 0.69, 1)))))


def varint_bits(v):
    out = []
    while True:
        b = v & 0x7F
        v >>= 7
        byte = b | (0x80 if v else 0)
        out.extend(((byte >> (7 - i)) & 1) for i in range(8))
        if not v:
            return out


def encode_class(pos, nc):
    m = len(pos)
    k = rice_k(nc, m)
    gaps = np.diff(np.concatenate([[-1], pos])) - 1
    q = gaps >> k
    r = gaps & ((1 << k) - 1)
    un = np.ones(int(q.sum()) + m, dtype=np.uint8)
    un[np.cumsum(q + 1) - 1] = 0
    if k:
        rb = ((r[:, None] >> np.arange(k - 1, -1, -1)) & 1).astype(np.uint8).ravel()
    else:
        rb = np.zeros(0, np.uint8)
    return np.concatenate([un, rb])


def _sorted_hash(md):
    if not hasattr(md, "sh"):
        allh = np.concatenate([lv[6] for lv in md.lv]) if md.lv else np.zeros(0, np.uint64)
        md.order = np.argsort(allh)
        md.sh = allh[md.order]
    return md.sh, md.order


def build(text, shared):
    budget = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    md = model(shared)
    sh, order = _sorted_hash(md)
    ns = sorted(md.dict_ns | set(BLOOM))
    hs = all_hashes(text, ns)
    present = np.zeros(md.D, bool)
    bloom_h = []
    for n in ns:
        h = np.unique(hs[n])
        hit = np.zeros(len(h), bool)
        if n in md.dict_ns and md.D:
            at = np.minimum(np.searchsorted(sh, h), md.D - 1)
            hit = sh[at] == h
            present[order[at[hit]]] = True
        if n in BLOOM:
            hb = h[~hit]
            if len(md.stop):
                top = (hb >> np.uint64(32)).astype(np.uint32)
                at = np.minimum(np.searchsorted(md.stop, top), len(md.stop) - 1)
                hb = hb[md.stop[at] != top]
            bloom_h.append(hb)
    unknown = set()
    while True:
        sec = encode_dict(md, present, unknown)
        if len(sec) + 2 <= budget * CAP:
            break
        # mark the costliest still-known class of the longest level unknown
        li = max(li for li in range(len(md.lv)) if any((li, c) not in unknown for c in range(md.ncls)))
        c = next(c for c in range(md.ncls) if (li, c) not in unknown)
        unknown.add((li, c))
    avail = budget - 2 - len(sec)
    lo = np.unique(np.concatenate(bloom_h)) & np.uint64(M32) if bloom_h else np.zeros(0, np.uint64)
    return len(sec).to_bytes(2, "little") + sec + encode_bloom(lo, avail)


def bloom_bits(lo, size):
    return np.unique((lo * np.uint64(size)) >> np.uint64(32)).astype(np.int64)


def encode_bloom_size(lo, size):
    pos = bloom_bits(lo, size)
    flag = 1 if len(pos) * 2 > size else 0
    if flag:
        mask = np.ones(size, bool); mask[pos] = False
        pos = np.flatnonzero(mask)
    head = np.array(varint_bits(len(pos) * 2 + flag), np.uint8)
    body = encode_class(pos, size) if len(pos) else np.zeros(0, np.uint8)
    return size.to_bytes(4, "little") + np.packbits(np.concatenate([head, body])).tobytes()


def encode_bloom(lo, avail):
    if avail <= 8 or len(lo) == 0:
        return b""
    # largest virtual size whose coded form fits
    lo_s, hi_s = 8, max(16, avail * 8 * 8)
    best = None
    while hi_s - lo_s > max(4, lo_s // 2000):
        mid = (lo_s + hi_s) // 2
        enc = encode_bloom_size(lo, mid)
        if len(enc) <= avail:
            lo_s, best = mid, enc
        else:
            hi_s = mid
    if best is None:
        return b""
    return best


def encode_dict(md, present, unknown):
    view = np.ones(md.D, bool)   # decoded view
    head, body = [], []
    for li, (n, start, cnt, cls, maj, parents, _) in enumerate(md.lv):
        sl = slice(start, start + cnt)
        cand = np.ones(cnt, bool)
        if parents:
            pl = md.lv[li - 1]
            pv = np.append(view[pl[1]:pl[1] + pl[2]], True)
            for pa in parents:
                cand &= pv[pa]
        tru = present[sl]
        v = cand.copy()
        for c in range(md.ncls):
            if (li, c) in unknown:
                head.extend(varint_bits(0))
                continue
            sel = np.flatnonzero(cand & (cls == c))
            seg = tru[sel]
            mino = np.flatnonzero(seg != bool(maj[c]))
            head.extend(varint_bits(len(mino) + 1))
            if len(mino):
                body.append(encode_class(mino, len(sel)))
            v[sel] = seg
        view[sl] = v
    allbits = np.concatenate([np.array(head, np.uint8)] + body) if body else np.array(head, np.uint8)
    return np.packbits(allbits).tobytes()


# ---------------------------------------------------------------- query
_SUMS = {}
_Q = {}


def decode(summary, md):
    ns = int.from_bytes(summary[:2], "little")
    bits = np.unpackbits(np.frombuffer(summary, np.uint8, ns, 2))
    p = 0
    ms = []
    for _ in range(len(md.lv) * md.ncls):
        v = 0; s = 0
        while True:
            byte = 0
            for i in range(8):
                byte = (byte << 1) | int(bits[p + i])
            p += 8
            v |= (byte & 0x7F) << s; s += 7
            if not byte & 0x80:
                break
        ms.append(v)
    view = np.ones(md.D, bool)
    zeros_all = np.flatnonzero(bits == 0)
    for li, (n, start, cnt, cls, maj, parents, _) in enumerate(md.lv):
        cand = np.ones(cnt, bool)
        if parents:
            pl = md.lv[li - 1]
            pv = np.append(view[pl[1]:pl[1] + pl[2]], True)
            for pa in parents:
                cand &= pv[pa]
        v = cand.copy()
        for c in range(md.ncls):
            mm = ms[li * md.ncls + c]
            if mm == 0:
                continue
            m = mm - 1
            sel = np.flatnonzero(cand & (cls == c))
            seg = np.full(len(sel), bool(maj[c]))
            if m:
                k = rice_k(len(sel), m)
                zi = np.searchsorted(zeros_all, p)
                zeros = zeros_all[zi:zi + m] - p
                q = np.diff(np.concatenate([[-1], zeros])) - 1
                p += int(zeros[-1]) + 1
                if k:
                    rb = bits[p:p + m * k].reshape(m, k).astype(np.int64)
                    r = rb @ (1 << np.arange(k - 1, -1, -1))
                    p += m * k
                else:
                    r = 0
                pos = np.cumsum(((q << k) | r) + 1) - 1
                seg[pos] = not maj[c]
            v[sel] = seg
        view[start:start + cnt] = v
    bl = summary[2 + ns:]
    if len(bl) < 4:
        return np.packbits(view, bitorder="little").tobytes(), b"", 0
    size = int.from_bytes(bl[:4], "little")
    bb = np.unpackbits(np.frombuffer(bl, np.uint8, len(bl) - 4, 4))
    p = 0
    v = 0; s = 0
    while True:
        byte = 0
        for i in range(8):
            byte = (byte << 1) | int(bb[p + i])
        p += 8
        v |= (byte & 0x7F) << s; s += 7
        if not byte & 0x80:
            break
    flag, m = v & 1, v >> 1
    pos = np.zeros(0, np.int64)
    if m:
        k = rice_k(size, m)
        zeros = np.flatnonzero(bb[p:] == 0)[:m]
        q = np.diff(np.concatenate([[-1], zeros])) - 1
        p += int(zeros[-1]) + 1
        if k:
            r = bb[p:p + m * k].reshape(m, k).astype(np.int64) @ (1 << np.arange(k - 1, -1, -1))
        else:
            r = 0
        pos = np.cumsum(((q << k) | r) + 1) - 1
    bits = np.full(size, bool(flag))
    bits[pos] = not flag
    return np.packbits(view, bitorder="little").tobytes(), np.packbits(bits, bitorder="little").tobytes(), size


def probes(query, shared):
    r = _Q.get(query)
    if r is None:
        md = model(shared)
        dp, bp = [], []
        for n in sorted(md.dict_ns | set(BLOOM)):
            for i in range(len(query) - n + 1):
                h = py_hash(query[i:i + n])
                j = md.index.get(h) if n in md.dict_ns else None
                if j is not None:
                    dp.append((j >> 3, 1 << (j & 7)))
                elif n in BLOOM and (h >> 32) not in md.stopset:
                    bp.append(h & M32)
        r = _Q[query] = (tuple(dict.fromkeys(dp)), tuple(dict.fromkeys(bp)))
    return r


def may_contain(summary, query, shared):
    dp, bp = probes(query, shared)
    s = _SUMS.get(summary)
    if s is None:
        s = _SUMS[summary] = decode(summary, model(shared))
    pres, bloom, size = s
    for byte, mask in dp:
        if not pres[byte] & mask:
            return False
    if size:
        for x in bp:
            p = (x * size) >> 32
            if not bloom[p >> 3] >> (p & 7) & 1:
                return False
    return True
