import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
N = 4
THETA4 = 0.3               # 4-grams with df >= THETA4 go in the exact universe
DROP = 0.995               # entries with df above this are never checked
DICT_LENGTHS = (6, 10, 16)
DICT_COST = 8000           # expected coded bits spent on the dictionary
P1 = 60
CAND_MIN = 0.1
STEP2 = 4
STEP4 = 10
EDGES = (0.0, 0.03, 0.06, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7,
         0.75, 0.8, 0.85, 0.9, 0.93, 0.96, 0.98, 1.01)
MUL = np.uint64(0x9E3779B97F4A7C15)
GOLD = 0x9E3779B97F4A7C15
M64 = (1 << 64) - 1


def _pack(buf, off, n, w):
    c = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        c |= buf[off + j:off + j + w].astype(np.uint64) << np.uint64(8 * j)
    return c


def ghash(buf, n):
    w = len(buf) - n + 1
    if w <= 0:
        return np.zeros(0, dtype=np.uint64)
    h = np.full(w, n, dtype=np.uint64)
    for off in range(0, n, 8):
        h ^= _pack(buf, off, min(8, n - off), w)
        h *= MUL
        h ^= h >> np.uint64(29)
    return h


def codes4(buf):
    return _pack(buf, 0, N, max(len(buf) - N + 1, 0))


# ---------------------------------------------------------------- train

def train(partitions) -> bytes:
    first, seen4 = [], []
    cand = df = None
    n2 = 0
    for i, text in enumerate(partitions):
        buf = np.frombuffer(text, dtype=np.uint8)
        if i % STEP4 == 0:
            seen4.append(np.unique(codes4(buf)))
        if i < P1:
            first.append([np.unique(ghash(buf, L)) for L in DICT_LENGTHS])
            if i == P1 - 1:
                cand = []
                for li in range(len(DICT_LENGTHS)):
                    k, c = np.unique(np.concatenate([f[li] for f in first]), return_counts=True)
                    cand.append(k[c >= CAND_MIN * P1])
                first = None
                df = [np.zeros(len(c), dtype=np.int64) for c in cand]
                occ = [np.zeros(len(c), dtype=np.int64) for c in cand]
            continue
        if i % STEP2:
            continue
        n2 += 1
        for li, L in enumerate(DICT_LENGTHS):
            k, c = np.unique(ghash(buf, L), return_counts=True)
            at = np.minimum(np.searchsorted(cand[li], k), len(cand[li]) - 1)
            hit = cand[li][at] == k
            df[li][at[hit]] += 1
            occ[li][at[hit]] += c[hit]
    g, c = np.unique(np.concatenate(seen4), return_counts=True)
    f4 = c / len(seen4)
    # entries: (p, L, key)
    lens, keys, probs = [], [], []
    m = f4 >= THETA4
    lens.append(np.full(m.sum(), N)); keys.append(g[m]); probs.append(f4[m])
    stop4 = g[f4 > DROP]
    ents = []
    for li, L in enumerate(DICT_LENGTHS):
        f = df[li] / max(n2, 1)
        for lo, hi in ((0.01, 0.2), (0.2, DROP)):
            mm = (f > lo) & (f <= hi)
            tot = occ[li][mm].sum()
            if tot == 0:
                continue
            w = occ[li][mm] / tot
            pp = np.clip(f[mm], 1e-4, 1 - 1e-4)
            hh = -(pp * np.log2(pp) + (1 - pp) * np.log2(1 - pp)) + 0.05
            for wk, key, p, h in zip(w, cand[li][mm], f[mm], hh):
                ents.append((wk / h, L, int(key), p, h))
    ents.sort(reverse=True)
    spent, chosen = 0.0, []
    for e in ents:
        if spent + e[4] > DICT_COST:
            break
        spent += e[4]
        chosen.append(e)
    ents = chosen
    lens.append(np.array([e[1] for e in ents])); keys.append(np.array([e[2] for e in ents], dtype=np.uint64))
    probs.append(np.array([e[3] for e in ents]))
    lens = np.concatenate(lens).astype(np.uint8)
    keys = np.concatenate(keys).astype(np.uint64)
    probs = np.concatenate(probs)
    keep = probs <= DROP
    lens, keys, probs = lens[keep], keys[keep], probs[keep]
    order = np.argsort(probs, kind="stable")
    lens, keys, probs = lens[order], keys[order], probs[order]
    band = np.searchsorted(np.array(EDGES), probs, side="right") - 1
    counts = np.bincount(band, minlength=len(EDGES) - 1)
    out = [np.array([len(stop4), len(keys)], dtype="<u4").tobytes(), stop4.astype("<u4").tobytes(),
           counts.astype("<u4").tobytes(), lens.tobytes(), keys.astype("<u8").tobytes()]
    return b"".join(out)


# ---------------------------------------------------------------- shared parsing

_PARSED = {}


def _parse(shared):
    p = _PARSED.get(shared)
    if p is not None:
        return p
    ns, nk = np.frombuffer(shared, dtype="<u4", count=2).tolist()
    off = 8
    stop4 = np.frombuffer(shared, dtype="<u4", count=ns, offset=off).astype(np.uint64); off += 4 * ns
    nb = len(EDGES) - 1
    counts = np.frombuffer(shared, dtype="<u4", count=nb, offset=off).astype(np.int64); off += 4 * nb
    lens = np.frombuffer(shared, dtype=np.uint8, count=nk, offset=off); off += nk
    keys = np.frombuffer(shared, dtype="<u8", count=nk, offset=off)
    bands = []
    s = 0
    for j, c in enumerate(counts.tolist()):
        mid = (EDGES[j] + EDGES[j + 1]) / 2
        bands.append((s, c, mid > 0.5))
        s += c
    by_len = {}
    for L in sorted(set(lens.tolist())):
        idx = np.flatnonzero(lens == L)
        o = np.argsort(keys[idx])
        by_len[L] = (keys[idx][o], idx[o])
    lookup = {}
    for L, (k, idx) in by_len.items():
        for kk, ii in zip(k.tolist(), idx.tolist()):
            lookup[(L, kk)] = ii
    limit = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS))
    p = _PARSED[shared] = dict(stop4=stop4, stopset=frozenset(stop4.tolist()), bands=bands, nk=nk,
                               by_len=by_len, lookup=lookup, limit=limit)
    return p


# ---------------------------------------------------------------- rice coding

def _rice_bits(pos, r):
    """Bits (uint8 0/1) for sorted positions: remainders then unary quotients."""
    d = np.diff(np.concatenate([[-1], pos])) - 1
    q = d >> r
    rem = d & ((1 << r) - 1)
    rb = ((rem[:, None] >> np.arange(r)) & 1).astype(np.uint8).ravel() if r else np.zeros(0, np.uint8)
    ub = np.zeros(int(q.sum()) + len(q), dtype=np.uint8)
    ub[np.cumsum(q + 1) - 1] = 1
    return np.concatenate([rb, ub])


def _best_r(pos):
    d = np.diff(np.concatenate([[-1], pos])) - 1
    best = None
    for r in range(0, 20):
        cost = len(d) * (r + 1) + int((d >> r).sum())
        if best is None or cost < best[0]:
            best = (cost, r)
    return best


def build(text: bytes, shared: bytes) -> bytes:
    P = _parse(shared)
    buf = np.frombuffer(text, dtype=np.uint8)
    present = np.zeros(P["nk"], dtype=bool)
    codes = codes4(buf)
    for L, (k, idx) in P["by_len"].items():
        if len(k) == 0:
            continue
        h = np.unique(codes if L == N else ghash(buf, L))
        at = np.minimum(np.searchsorted(k, h), len(k) - 1)
        hit = k[at] == h
        present[idx[at[hit]]] = True
    # header: per band count (u16), r (u8); flag r=255 => band stored as all present
    header = []
    chunks = []
    plan = []
    for s, c, flip in P["bands"]:
        x = present[s:s + c]
        pos = np.flatnonzero(~x if flip else x)
        cost, r = _best_r(pos) if len(pos) else (0, 0)
        plan.append([s, c, flip, pos, cost, r])
    limit = P["limit"]
    hdr_bytes = 3 * len(plan) + 2
    total = sum(p[4] for p in plan)
    # make room if needed (sound: treat a band as all present)
    while (total + 7) // 8 + hdr_bytes > limit - 512:
        worst = max(range(len(plan)), key=lambda j: plan[j][4])
        total -= plan[worst][4]
        plan[worst][4] = 0
        plan[worst][5] = 255
        plan[worst][3] = np.zeros(0, dtype=np.int64)
    for s, c, flip, pos, cost, r in plan:
        header.append(np.array([len(pos)], dtype="<u2").tobytes() + bytes([r]))
        if r != 255 and len(pos):
            chunks.append(_rice_bits(pos.astype(np.int64), r))
    stream = np.packbits(np.concatenate(chunks) if chunks else np.zeros(0, np.uint8), bitorder="little").tobytes()
    head = b"".join(header)
    used = len(head) + len(stream) + 2
    bsize = (limit - used) * 8
    # bloom over 4-grams not in universe / stop
    univ4 = P["by_len"].get(N, (np.zeros(0, np.uint64), None))[0]
    rest = np.unique(codes)
    for arr in (univ4, P["stop4"]):
        if len(arr):
            at = np.minimum(np.searchsorted(arr, rest), len(arr) - 1)
            rest = rest[arr[at] != rest]
    bits = np.zeros(bsize, dtype=bool)
    pos = ((rest * MUL) >> np.uint64(32)) % np.uint64(bsize)
    bits[pos.astype(np.int64)] = True
    bloom = np.packbits(bits, bitorder="little").tobytes()
    return np.array([len(stream)], dtype="<u2").tobytes() + head + stream + bloom


# ---------------------------------------------------------------- query

_DEC = {}


def _decode(summary, P):
    nst = int.from_bytes(summary[:2], "little")
    nb = len(P["bands"])
    head = summary[2:2 + 3 * nb]
    stream = np.unpackbits(np.frombuffer(summary, dtype=np.uint8, count=nst, offset=2 + 3 * nb), bitorder="little")
    present = np.ones(P["nk"], dtype=bool)
    at = 0
    for j, (s, c, flip) in enumerate(P["bands"]):
        cnt = head[3 * j] | head[3 * j + 1] << 8
        r = head[3 * j + 2]
        if r == 255:
            continue
        x = np.zeros(c, dtype=bool)
        if cnt:
            rb = stream[at:at + cnt * r].reshape(cnt, r) if r else np.zeros((cnt, 0), np.uint8)
            rem = (rb.astype(np.int64) << np.arange(r)).sum(1) if r else np.zeros(cnt, np.int64)
            at += cnt * r
            ones = np.flatnonzero(stream[at:])[:cnt]
            q = np.diff(np.concatenate([[-1], ones])) - 1
            at += int(ones[-1]) + 1
            d = (q << r) | rem
            pos = np.cumsum(d + 1) - 1
            x[pos] = True
        present[s:s + c] = ~x if flip else x
    bloom = summary[2 + 3 * nb + nst:]
    return np.packbits(present, bitorder="little").tobytes(), bloom, len(bloom) * 8


_QCACHE = {}


def _checks(query, shared):
    P = _parse(shared)
    buf = np.frombuffer(query, dtype=np.uint8)
    uni = set()
    blo = set()
    lookup = P["lookup"]
    for L in DICT_LENGTHS:
        if len(buf) >= L:
            for h in ghash(buf, L).tolist():
                j = lookup.get((L, h))
                if j is not None:
                    uni.add(j)
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        j = lookup.get((N, code))
        if j is not None:
            uni.add(j)
        elif code not in P["stopset"]:
            blo.add(((code * GOLD) & M64) >> 32)
    return tuple((j >> 3, 1 << (j & 7)) for j in sorted(uni)), tuple(sorted(blo))


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    key = (query, shared)
    chk = _QCACHE.get(key)
    if chk is None:
        chk = _QCACHE[key] = _checks(query, shared)
    dec = _DEC.get(summary)
    if dec is None:
        dec = _DEC[summary] = _decode(summary, _parse(shared))
    bm, bloom, bsize = dec
    for byte, mask in chk[0]:
        if not bm[byte] & mask:
            return False
    for h in chk[1]:
        p = h % bsize
        if not bloom[p >> 3] & (1 << (p & 7)):
            return False
    return True
