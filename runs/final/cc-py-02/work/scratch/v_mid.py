"""Hybrid partition summary.

Frequent n-grams (lengths in SPEC, document frequency above a threshold learned by train) form a
shared dictionary; each partition stores, exactly, which dictionary entries it lacks (or has, for
bands where presence is the rarer event) as Rice-coded gap lists per df band. All 4-grams outside the
dictionary go into a one-hash Bloom filter that fills the remaining bytes.

may_contain returns False only when some n-gram of the query is a dictionary entry the partition
provably lacks, or a non-dictionary 4-gram whose Bloom bit is clear.
"""
import math
import struct

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 4
CHUNK = 150
# (n, df threshold) of the exact dictionary
SPEC = ((4, 0.35), (6, 0.4), (8, 0.4), (12, 0.4), (16, 0.4))
BLOOM_N = 4
EDGES = (0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98, 0.995, 1.01)
M64 = (1 << 64) - 1
P_HASH = 0x100000001B3
C_BLOOM = 0x9E3779B97F4A7C15


def codes_of(buf: np.ndarray, n: int) -> np.ndarray:
    w = max(len(buf) - n + 1, 0)
    if n <= 8:
        c = np.zeros(w, dtype=np.uint64)
        for j in range(n):
            c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
        return c
    h = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        h = (h * np.uint64(P_HASH)) ^ buf[j:j + w].astype(np.uint64)
    return h


def code_py(s: bytes, n: int) -> int:
    if n <= 8:
        return int.from_bytes(s, "little")
    h = 0
    for b in s:
        h = ((h * P_HASH) & M64) ^ b
    return h


def keyhash_np(codes):
    return (codes * np.uint64(2654435761 + BLOOM_N * 1000003)) ^ (codes >> np.uint64(29))


def keyhash_py(c):
    return ((c * (2654435761 + BLOOM_N * 1000003)) & M64) ^ (c >> 29)


# ---------------------------------------------------------------- train

def train(partitions) -> bytes:
    acc = {n: [] for n, _ in SPEC}
    raw = {n: {} for n, _ in SPEC}
    pending = {n: [] for n, _ in SPEC}
    texts = []
    total = 0

    def flush():
        for n, t in SPEC:
            if not pending[n]:
                continue
            g, c = np.unique(np.concatenate([u for u, _ in pending[n]]), return_counts=True)
            tk = MID_LO if n == BLOOM_N else t
            keep = c >= max(1, int(0.5 * tk * len(texts)))
            g, c = g[keep], c[keep]
            acc[n].append((g, c))
            if n > 8:
                missing = np.array([x for x in g.tolist() if x not in raw[n]], dtype=np.uint64)
                for (u, first), buf in zip(pending[n], texts):
                    if not len(missing):
                        break
                    at = np.minimum(np.searchsorted(u, missing), len(u) - 1)
                    hit = u[at] == missing
                    for x, p in zip(missing[hit].tolist(), first[at[hit]].tolist()):
                        raw[n][x] = bytes(buf[p:p + n])
                    missing = missing[~hit]
            pending[n] = []
        texts.clear()

    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        buf = np.frombuffer(text, dtype=np.uint8)
        for n, _ in SPEC:
            if n > 8:
                pending[n].append(np.unique(codes_of(buf, n), return_index=True))
            else:
                pending[n].append((np.unique(codes_of(buf, n)), None))
        texts.append(buf)
        total += 1
        if len(texts) == CHUNK:
            flush()
    if texts:
        flush()
    out = [struct.pack("<I", len(SPEC))]
    for n, t in SPEC:
        g = np.concatenate([a for a, _ in acc[n]])
        c = np.concatenate([b for _, b in acc[n]])
        g, inv = np.unique(g, return_inverse=True)
        cnt = np.bincount(inv, weights=c)
        f = cnt / max(total, 1)
        if n == BLOOM_N:
            mid = np.sort(g[(f >= MID_LO) & (f < t)]).astype("<u4")
        sel = f >= t
        g, f = g[sel], f[sel]
        order = np.argsort(-f, kind="stable")
        g, f = g[order], f[order]
        q = np.minimum(np.round(f * 1000), 1000).astype("<u2")
        if n <= 8:
            rawb = b"".join(int(x).to_bytes(8, "little")[:n] for x in g.tolist())
        else:
            rawb = b"".join(raw[n][x] for x in g.tolist())
        out.append(struct.pack("<II", n, len(g)))
        out.append(rawb)
        out.append(q.tobytes())
    out.append(struct.pack("<I", len(mid)))
    out.append(mid.tobytes())
    return b"".join(out)


# ---------------------------------------------------------------- shared parsing

_SHARED = {}
_ORDER = {}
_MID = {}


def parse_shared(shared: bytes):
    got = _SHARED.get(shared)
    if got is not None:
        return got
    (ns,) = struct.unpack_from("<I", shared, 0)
    off = 4
    dicts = []
    for _ in range(ns):
        n, cnt = struct.unpack_from("<II", shared, off)
        off += 8
        rawb = shared[off:off + n * cnt]
        off += n * cnt
        q = np.frombuffer(shared, dtype="<u2", count=cnt, offset=off).astype(np.float64) / 1000
        off += 2 * cnt
        strings = [rawb[i * n:(i + 1) * n] for i in range(cnt)]
        g = np.array([code_py(x, n) for x in strings], dtype=np.uint64)
        b = np.searchsorted(np.array(EDGES), q, side="right")
        bands = []
        start = 0
        while start < cnt:
            end = start
            while end < cnt and b[end] == b[start] and end - start < 60000:
                end += 1
            polarity = 1 if q[start:end].mean() >= 0.5 else 0  # 1: store absent ids
            bands.append((start, end, polarity))
            start = end
        sorter = np.argsort(g)
        lookup = {int(x): i for i, x in enumerate(g.tolist())}
        # sub-gram dependencies on smaller dictionaries: (dict index, ids array (cnt, k) with -1 = none)
        deps = []
        for dj, (m, _, _, _, lk, _, _) in enumerate(dicts):
            k = n - m + 1
            sub = np.full((cnt, k), -1, dtype=np.int64)
            for i, x in enumerate(strings):
                for o in range(k):
                    v = lk.get(code_py(x[o:o + m], m))
                    if v is not None:
                        sub[i, o] = v
            deps.append((dj, sub))
        dicts.append((n, g[sorter], sorter, bands, lookup, deps, strings))
    (nmid,) = struct.unpack_from("<I", shared, off)
    mid = np.frombuffer(shared, dtype="<u4", count=nmid, offset=off + 4).astype(np.uint64)
    _MID[shared] = (mid, frozenset(mid.tolist()))
    order = []
    for di, d in enumerate(dicts):
        n = d[0]
        for bi, (start, end, pol) in enumerate(d[3]):
            # drop low-df bands of long dictionaries first, then of the 4-gram dictionary
            order.append((n == BLOOM_N, start / max(len(d[1]), 1) * -1, -n, di, bi))
    order.sort()
    _ORDER[shared] = [(di, bi) for *_, di, bi in order]
    got = dicts
    _SHARED[shared] = got
    return got


def eligible(deps, pres_list, cnt):
    """Entries whose sub-grams in smaller dictionaries are all present."""
    ok = np.ones(cnt, dtype=bool)
    for dj, sub in deps:
        p = np.concatenate([pres_list[dj], [True]])
        ok &= p[sub].all(axis=1)
    return ok


# ---------------------------------------------------------------- bit IO

def rice_encode(ids: np.ndarray, out: list):
    """Append bits (list of np bool arrays) coding the sorted ids."""
    k = len(ids)
    gaps = np.diff(np.concatenate([[-1], ids])) - 1 if k else np.zeros(0, np.int64)
    best_r, best_c = 0, None
    for r in range(16):
        c = k * (r + 1) + int((gaps >> r).sum())
        if best_c is None or c < best_c:
            best_r, best_c = r, c
    r = best_r
    hdr = np.array([(k >> i) & 1 for i in range(16)] + [(r >> i) & 1 for i in range(4)], dtype=bool)
    out.append(hdr)
    if k == 0:
        return
    qs = gaps >> r
    unary = np.zeros(int(qs.sum()) + k, dtype=bool)
    unary[np.cumsum(qs + 1) - 1] = True
    out.append(unary)
    if r:
        rem = gaps & ((1 << r) - 1)
        out.append(((rem[:, None] >> np.arange(r)) & 1).astype(bool).ravel())


def rice_decode(bits: np.ndarray, pos: int):
    k = int(bits[pos:pos + 16].dot(1 << np.arange(16)))
    r = int(bits[pos + 16:pos + 20].dot(1 << np.arange(4)))
    pos += 20
    if k == 0:
        return np.zeros(0, np.int64), pos
    ones = np.flatnonzero(bits[pos:])[:k]
    qs = np.diff(np.concatenate([[-1], ones])) - 1
    pos += int(ones[-1]) + 1
    if r:
        rem = bits[pos:pos + k * r].reshape(k, r).astype(np.int64).dot(1 << np.arange(r))
        pos += k * r
    else:
        rem = 0
    gaps = (qs << r) + rem
    ids = np.cumsum(gaps + 1) - 1
    return ids, pos


# ---------------------------------------------------------------- build

def encode_exact(dicts, presents, dropped, costs=None):
    out = [np.array([(len(dropped) >> i) & 1 for i in range(8)], dtype=bool)]
    eff_list = []
    for di, (n, gsorted, sorter, bands, _, deps, _) in enumerate(dicts):
        present = presents[di]
        ok = eligible(deps, eff_list, len(gsorted))
        eff = present.copy()
        for bi, (start, end, polarity) in enumerate(bands):
            if (di, bi) in dropped:
                eff[start:end] = True
                continue
            seg = present[start:end][ok[start:end]]
            ids = np.flatnonzero(~seg if polarity else seg)
            before = sum(len(x) for x in out)
            rice_encode(ids, out)
            if costs is not None:
                costs[(di, bi)] = sum(len(x) for x in out) - before
        eff_list.append(eff)
    return np.concatenate(out)


def build(text: bytes, shared: bytes) -> bytes:
    budget = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    dicts = parse_shared(shared)
    order = _ORDER[shared]
    buf = np.frombuffer(text, dtype=np.uint8)
    bloom_codes = np.zeros(0, dtype=np.uint64)
    presents = []
    for n, gsorted, sorter, bands, _, deps, _ in dicts:
        codes = np.unique(codes_of(buf, n))
        cnt = len(gsorted)
        present = np.zeros(cnt, dtype=bool)
        if cnt and len(codes):
            at = np.minimum(np.searchsorted(gsorted, codes), cnt - 1)
            hit = gsorted[at] == codes
            present[sorter[at[hit]]] = True
            if n == BLOOM_N:
                bloom_codes = codes[~hit]
        elif n == BLOOM_N:
            bloom_codes = codes
        presents.append(present)
    keys = keyhash_np(bloom_codes).tolist()
    mid = _MID[shared][0]
    if len(mid) and len(bloom_codes):
        at = np.minimum(np.searchsorted(mid, bloom_codes), len(mid) - 1)
        is_mid = (mid[at] == bloom_codes).tolist()
    else:
        is_mid = [False] * len(keys)
    vals = [key_val(h, im) for h, im in zip(keys, is_mid)]
    need = math.ceil(len(keys) * TARGET_BPK / 8) + 1 + 4 * 3 + 2
    allowed = (budget - 1 - need) * 8
    costs = {}
    bits = encode_exact(dicts, presents, set(), costs)
    total = len(bits)
    d = 0
    while total > allowed and d < len(order) and d < 255:
        total -= costs.get(order[d], 0)
        d += 1
    if d:
        while True:
            bits = encode_exact(dicts, presents, set(order[:d]))
            if len(bits) <= allowed or d >= min(len(order), 255):
                break
            d += 1
    head = np.packbits(bits, bitorder="little").tobytes()
    room = budget - len(head) - 1
    if room <= 0:
        raise ValueError("exact part over budget")
    return head + build_filter(keys, vals, room)


# ---------------------------------------------------------------- ribbon filter

W = 128
LOAD = 0.965
MW = (1 << W) - 1
MAXCOLS = 3
TARGET_BPK = 1.05
MID_LO = 0.02
PRIO = 'mid'


def mix(x):
    x = ((x ^ (x >> 31)) * 0x7FB5D329728EA185) & M64
    x = ((x ^ (x >> 27)) * 0x81DADEF4BC2DD44D) & M64
    return x ^ (x >> 33)


def key_cls(h):
    return mix(h ^ 0xA5A5A5A5DEADBEEF) >> 48


def key_val(h, is_mid):
    preferred = is_mid if PRIO == 'mid' else not is_mid
    return key_cls(h) + (0 if preferred else 65536)


def key_col(h, colseed):
    x = mix(h ^ ((colseed * 0x9E3779B97F4A7C15) & M64))
    return x >> 32, (mix(x) << 64) | mix(x ^ 0x5851F42D4C957F2D) | 1, (x >> 7) & 1


def ribbon_solve(keys, nbytes, colseed):
    m = nbytes * 8
    span = m - W + 1
    rows_c = [0] * m
    rows_r = [0] * m
    for h in keys:
        xs, c, r = key_col(h, colseed)
        s = xs % span
        while True:
            rc = rows_c[s]
            if rc == 0:
                rows_c[s] = c
                rows_r[s] = r
                break
            c ^= rc
            r ^= rows_r[s]
            if c == 0:
                if r:
                    return None
                break
            tz = (c & -c).bit_length() - 1
            s += tz
            c >>= tz
    win = 0
    out = 0
    for i in range(m - 1, -1, -1):
        c = rows_c[i]
        b = (rows_r[i] ^ (((c >> 1) & win).bit_count() & 1)) if c else 0
        win = ((win << 1) | b) & MW
        out = (out << 1) | b
    return out.to_bytes(nbytes, "little")


def bloom_bytes(keys, nbytes):
    m = nbytes * 8
    bloom = np.zeros(m, dtype=bool)
    if keys:
        h = np.array(keys, dtype=np.uint64)
        pos = ((h * np.uint64(C_BLOOM)) >> np.uint64(32)) % np.uint64(m)
        bloom[pos.astype(np.int64)] = True
    return np.packbits(bloom, bitorder="little").tobytes()


def build_filter(keys, vals, room):
    n = len(keys)
    b0 = math.ceil((n / LOAD + W) / 8) + 1
    if n == 0 or 6 + b0 > room:
        return b"\x00" + bloom_bytes(keys, room)
    cls = sorted(vals)
    cols = [(b0, 0xFFFFFFFF)]
    rem = room - 6 - b0
    while len(cols) < MAXCOLS and rem > 6 + 24:
        cap = int(((rem - 6) * 8 - W) * LOAD)
        if cap >= n:
            t = 0xFFFFFFFF
            nb = min(rem - 6, math.ceil((n / LOAD + W) / 8) + 1)
        else:
            t = cls[cap] - 1
            nb = rem - 6
        if t < 0:
            break
        cols.append((nb, t))
        rem -= 6 + nb
    # give leftover bytes to the last column
    nb, t = cols[-1]
    cols[-1] = (nb + rem, t)
    for seed in range(64):
        datas = []
        for j, (nb, t) in enumerate(cols):
            sub = keys if t == 0xFFFFFFFF else [h for h, v in zip(keys, vals) if v <= t]
            d = ribbon_solve(sub, nb, j * 64 + seed + 1)
            if d is None:
                break
            datas.append(d)
        else:
            hdr = bytes([len(cols) | (seed << 2)]) + b"".join(struct.pack("<HI", nb, t) for nb, t in cols)
            return hdr + b"".join(datas)
    return b"\x00" + bloom_bytes(keys, room)


# ---------------------------------------------------------------- query

_DECODED = {}
_QUERIES = {}


def decode(summary: bytes, dicts, shared):
    bits = np.unpackbits(np.frombuffer(summary, dtype=np.uint8), bitorder="little").astype(bool)
    pos = 8
    dropped = set(_ORDER[shared][:int(bits[:8].dot(1 << np.arange(8)))])
    pres = []
    plist = []
    for di, (n, gsorted, sorter, bands, _, deps, _) in enumerate(dicts):
        present = np.zeros(len(gsorted), dtype=bool)
        ok = eligible(deps, plist, len(gsorted))
        for bi, (start, end, polarity) in enumerate(bands):
            if (di, bi) in dropped:
                present[start:end] = True
                continue
            idx = start + np.flatnonzero(ok[start:end])
            ids, pos = rice_decode(bits, pos)
            if polarity:
                present[idx] = True
                present[idx[ids]] = False
            else:
                present[idx[ids]] = True
        plist.append(present)
        pres.append(np.packbits(present, bitorder="little").tobytes())
    head = (pos + 7) // 8
    mode = summary[head]
    ncols, seed = mode & 3, mode >> 2
    if ncols == 0:
        return pres, None, (head + 1, (len(summary) - head - 1) * 8)
    off = head + 1 + 6 * ncols
    cols = []
    for j in range(ncols):
        nb, t = struct.unpack_from("<HI", summary, head + 1 + 6 * j)
        cols.append((off, nb * 8 - W + 1, t))
        off += nb
    return pres, seed, cols


def query_plan(query: bytes, dicts):
    checks = []
    bloom = []
    L = len(query)
    for di, (n, _, _, _, lookup, _, _) in enumerate(dicts):
        seen = set()
        for i in range(L - n + 1):
            c = code_py(query[i:i + n], n)
            if c in seen:
                continue
            seen.add(c)
            idx = lookup.get(c)
            if idx is not None:
                checks.append((di, idx >> 3, 1 << (idx & 7)))
            elif n == BLOOM_N:
                bloom.append((c, keyhash_py(c)))
    return checks, bloom


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    dicts = _SHARED.get(shared)
    if dicts is None:
        dicts = parse_shared(shared)
    plan = _QUERIES.get(query)
    if plan is None:
        plan = query_plan(query, dicts) + ({},)
        _QUERIES[query] = plan
    checks, bloom, rib = plan
    if not checks and not bloom:
        return True
    dec = _DECODED.get(summary)
    if dec is None:
        dec = decode(summary, dicts, shared)
        _DECODED[summary] = dec
    pres, seed, cols = dec
    for di, byte, mask in checks:
        if not pres[di][byte] & mask:
            return False
    if seed is None:
        start, m = cols
        for _, h in bloom:
            p = (((h * C_BLOOM) & M64) >> 32) % m
            if not (summary[start + (p >> 3)] >> (p & 7)) & 1:
                return False
        return True
    keyed = rib.get(seed)
    if keyed is None:
        midset = _MID[shared][1]
        keyed = [(key_val(h, c in midset), [key_col(h, j * 64 + seed + 1) for j in range(MAXCOLS)]) for c, h in bloom]
        rib[seed] = keyed
    for cl, per in keyed:
        for (off, span, t), (xs, c, r) in zip(cols, per):
            if cl > t:
                break
            s = xs % span
            a = off + (s >> 3)
            win = int.from_bytes(summary[a:a + 17], "little") >> (s & 7)
            if ((c & win).bit_count() & 1) != r:
                return False
    return True
