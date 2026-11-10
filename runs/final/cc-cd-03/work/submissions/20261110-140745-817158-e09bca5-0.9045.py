import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 3            # train samples every STEP-th partition
SPLIT_A = 3000      # partitions before this index pick candidates; later ones record presence
NS = (4, 6, 8)      # gram lengths with dictionary entries
N = 4               # gram length of the hashed filter
W = 1               # the filter keeps the minimizer of every W consecutive grams
CAND = {4: 120000, 6: 30000, 8: 15000}   # candidates per length
DICT_BITS = 24000   # bits given to the dictionary clusters
TAU = 0.2          # a merge may add this share of false positives for the merged gram
TAU_RARE = 0.4     # ... for grams in fewer than DF_SPLIT of partitions
DF_SPLIT = 0.1
TAU2 = 0.1         # ... and for the cluster's founding gram
MIN_DF = 0.003
MIN_DF2 = 0.01
SECOND = True
TAU_B = 0.3
TAU2_B = 0.03
PRUNE = 0.004
STOP = 0.995        # grams in at least this share of sampled partitions are assumed present
RUN_CHARS = b" \t\n\r-=*#/0._~+|"   # max run length of each, one byte each
H = 0x9E3779B97F4A7C15
BYTESET = len(RUN_CHARS) + 10
HEADER = len(RUN_CHARS) + 8 + 2 + 32     # runs, space indent mask (64 bits), tab indent mask (16 bits)
STATS = {}
POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)


def codes_of(data, n=N):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _merge(acc, pend):
    g, c = np.unique(np.concatenate(pend), return_counts=True)
    g2, inv = np.unique(np.concatenate([acc[0], g]), return_inverse=True)
    c2 = np.zeros(len(g2), np.int64)
    np.add.at(c2, inv, np.concatenate([acc[1], c]))
    return g2, c2


def _isin(sorted_arr, x):
    if len(sorted_arr) == 0:
        return np.zeros(len(x), bool)
    at = np.minimum(np.searchsorted(sorted_arr, x), len(sorted_arr) - 1)
    return sorted_arr[at] == x


# ---------------------------------------------------------------- train

def _collect(partitions):
    acc = {n: (np.zeros(0, np.uint64), np.zeros(0, np.int64)) for n in NS}
    pend = {n: [] for n in NS}
    seen_a = 0
    cand = None
    rows = []
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        if i < SPLIT_A:
            seen_a += 1
            for n in NS:
                pend[n].append(np.unique(codes_of(text, n)))
            if seen_a % 50 == 0:
                for n in NS:
                    g, c = _merge(acc[n], pend[n])
                    keep = c >= PRUNE * seen_a
                    acc[n] = (g[keep], c[keep])
                    pend[n] = []
            continue
        if cand is None:
            for n in NS:
                if pend[n]:
                    acc[n] = _merge(acc[n], pend[n])
                    pend[n] = []
            cand = {}
            for n in NS:
                g, c = acc[n]
                o = np.argsort(-c, kind="stable")[:CAND[n]]
                cand[n] = np.sort(g[o])
        row = [_isin(np.unique(codes_of(text, n)), cand[n]) for n in NS]
        rows.append(np.packbits(np.concatenate(row)))
    return cand, rows


def _relatives(n, code, index):
    """Dictionary grams sharing text with this gram: its sub-grams and its one-byte shifts."""
    out = []
    for m in NS:
        if m < n:
            mask = (1 << (8 * m)) - 1
            for s in range(n - m + 1):
                k = index[0].get((m, (code >> (8 * s)) & mask))
                if k is not None:
                    out.append(k)
    pmask = (1 << (8 * (n - 1))) - 1
    out.extend(index[1].get((n, code >> 8), ()))       # grams whose prefix is my suffix
    out.extend(index[2].get((n, code & pmask), ()))     # grams whose suffix is my prefix
    return out


def _cluster(cand, rows):
    R = len(rows)
    M = np.unpackbits(np.array(rows), axis=1)  # R x C
    ns, codes = [], []
    for n in NS:
        ns.append(np.full(len(cand[n]), n, np.int64))
        codes.append(cand[n])
    ns = np.concatenate(ns)
    codes = np.concatenate(codes)
    C = len(codes)
    M = M[:, :C]
    df = M.sum(0)
    V = np.packbits(M.T, axis=1)  # C x R/8
    del M
    stop = (df >= math.ceil(STOP * R))
    order = np.argsort(-df, kind="stable")
    order = order[(df[order] >= MIN_DF * R) & ~stop[order]]
    exact = {}
    pre = {}
    suf = {}
    index = (exact, pre, suf)
    cl_of = {}
    dropped = 0
    drop_list = []
    union = []
    core = []
    for k in order.tolist():
        n = int(ns[k])
        code = int(codes[k])
        pg = V[k]
        dg = int(df[k])
        tau = TAU if dg >= DF_SPLIT * R else TAU_RARE
        best = None
        cands = set()
        for r in _relatives(n, code, index):
            c = cl_of.get(r)
            if c is not None:
                cands.add(c)
        for c in cands:
            u = union[c]
            a = int(POP8[u & ~pg].sum())
            if a > tau * (R - dg):
                continue
            nu = u | pg
            cv = V[core[c]]
            dc = R - int(df[core[c]])
            b = int(POP8[nu & ~cv].sum())
            if b > TAU2 * dc:
                continue
            cost = a / max(R - dg, 1) + b / max(dc, 1)
            if best is None or cost < best[0]:
                best = (cost, c, nu)
        if best is not None:
            union[best[1]] = best[2]
            cl_of[k] = best[1]
        elif len(union) < DICT_BITS:
            cl_of[k] = len(union)
            union.append(pg.copy())
            core.append(k)
        else:
            dropped += 1
            drop_list.append(k)
            continue
        exact[(n, code)] = k
        pre.setdefault((n, code & ((1 << (8 * (n - 1))) - 1)), []).append(k)
        suf.setdefault((n, code >> 8), []).append(k)
    merged2 = 0
    if SECOND and union:
        drop = np.array([k for k in drop_list if ns[k] == N and df[k] >= MIN_DF2 * R], dtype=np.int64)
        Ub = np.unpackbits(np.array(union), axis=1)[:, :R].astype(np.float32)
        udfs = Ub.sum(1)
        cdf = df[np.array(core)].astype(np.float32)
        for s0 in range(0, len(drop), 512):
            ks = drop[s0:s0 + 512]
            Vb = np.unpackbits(V[ks], axis=1)[:, :R].astype(np.float32)
            O = Ub @ Vb.T  # clusters x batch
            changed = set()
            for j, k in enumerate(ks.tolist()):
                dg = float(df[k])
                a = udfs - O[:, j]
                b = dg - O[:, j]
                ok = (a <= TAU_B * (R - dg)) & (b <= TAU2_B * (R - cdf))
                if not ok.any():
                    continue
                cost = np.where(ok, a / max(R - dg, 1) + b / np.maximum(R - cdf, 1), np.inf)
                c = int(np.argmin(cost))
                union[c] = union[c] | V[k]
                cl_of[k] = c
                changed.add(c)
                merged2 += 1
            for c in changed:
                Ub[c] = np.unpackbits(union[c])[:R]
                udfs[c] = Ub[c].sum()
    STATS.update(processed=len(order), dropped=dropped, clusters=len(union), merged2=merged2)
    # renumber clusters by union df, descending
    udf = np.array([int(POP8[u].sum()) for u in union], dtype=np.int64)
    rank = np.empty(len(union), np.int64)
    rank[np.argsort(-udf, kind="stable")] = np.arange(len(union))
    entries = {n: ([], []) for n in NS}
    for k, c in cl_of.items():
        entries[int(ns[k])][0].append(int(codes[k]))
        entries[int(ns[k])][1].append(int(rank[c]))
    stop4 = codes[stop & (ns == N)]
    return stop4, entries, len(union)


def train(partitions) -> bytes:
    cand, rows = _collect(partitions)
    if not rows:
        return b""
    return _pack(*_cluster(cand, rows))


def _pack(stop4, entries, nbits):
    out = [np.array([len(stop4), nbits], dtype="<u4").tobytes(), stop4.astype("<u4").tobytes()]
    for n in NS:
        cs, bs = entries[n]
        o = np.argsort(np.array(cs, dtype=np.uint64))
        out.append(np.array([len(cs)], dtype="<u4").tobytes())
        raw = np.frombuffer(np.array(cs, dtype=np.uint64)[o].astype("<u8").tobytes(), np.uint8).reshape(-1, 8)
        out.append(np.ascontiguousarray(raw[:, :n]).tobytes())
        out.append(np.array(bs, dtype=np.int64)[o].astype("<u2").tobytes())
    return b"".join(out)


# ---------------------------------------------------------------- shared parsing

_CACHE = {}


def _parse(shared):
    r = _CACHE.get(shared)
    if r is not None:
        return r
    bits = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    per = {}
    dicmap = {}
    stop = np.zeros(0, np.uint64)
    nbits = 0
    if shared:
        ns_, nbits = np.frombuffer(shared[:8], dtype="<u4").tolist()
        o = 8
        stop = np.frombuffer(shared[o:o + 4 * ns_], dtype="<u4").astype(np.uint64)
        o += 4 * ns_
        for n in NS:
            cnt = int(np.frombuffer(shared[o:o + 4], dtype="<u4")[0])
            o += 4
            raw = np.zeros((cnt, 8), np.uint8)
            raw[:, :n] = np.frombuffer(shared[o:o + n * cnt], dtype=np.uint8).reshape(cnt, n)
            cs = raw.view("<u8").ravel().astype(np.uint64)
            o += n * cnt
            bs = np.frombuffer(shared[o:o + 2 * cnt], dtype="<u2").astype(np.int64)
            o += 2 * cnt
            per[n] = (cs, bs)
            dicmap[n] = dict(zip(cs.tolist(), bs.tolist()))
    bloom = bits - HEADER * 8 - nbits
    r = dict(stop=np.sort(stop), stopset=frozenset(stop.tolist()), per=per, dicmap=dicmap,
             bits=bits, bloom=bloom, nd=nbits, qcache={})
    _CACHE[shared] = r
    return r


# ---------------------------------------------------------------- build

def _header(buf):
    header = bytearray(HEADER)
    if not len(buf):
        return header
    change = np.flatnonzero(buf[1:] != buf[:-1])
    starts = np.concatenate([[0], change + 1])
    ends = np.concatenate([change + 1, [len(buf)]])
    lens = ends - starts
    vals = buf[starts]
    for k, ch in enumerate(RUN_CHARS):
        sel = lens[vals == ch]
        header[k] = min(int(sel.max()), 255) if len(sel) else 0
    # indentation: after a newline, the run that follows; exact length for spaces / tabs
    nl = np.flatnonzero(vals == 10)
    nxt = nl + 1
    nxt = nxt[nxt < len(vals)]
    smask = 0
    tmask = 0
    nv = vals[nxt]
    nlens = lens[nxt]
    for ln in np.unique(np.minimum(nlens[nv == 32], 63)).tolist():
        smask |= 1 << ln
    for ln in np.unique(np.minimum(nlens[nv == 9], 15)).tolist():
        tmask |= 1 << ln
    if ((nv != 32) & (nv != 9)).any() or (lens[nl] > 1).any() or vals[-1] == 10:
        smask |= 1
        tmask |= 1
    header[len(RUN_CHARS):len(RUN_CHARS) + 8] = smask.to_bytes(8, "little")
    header[len(RUN_CHARS) + 8:BYTESET] = tmask.to_bytes(2, "little")
    present = np.zeros(256, bool)
    present[vals] = True
    header[BYTESET:BYTESET + 32] = np.packbits(present, bitorder="little").tobytes()
    return header


MAXK = np.uint64(0xFFFFFFFFFFFFFFFF)


def _minimizers(c, S):
    """Grams of the filter: in each window of W consecutive N-grams, the one with the least key,
    where grams in the dictionary or stop-list have the greatest key (and are never inserted)."""
    known = _isin(S["stop"], c)
    if N in S["per"]:
        known |= _isin(S["per"][N][0], c)
    if W <= 1:
        return np.unique(c[~known])
    key = c * np.uint64(H)
    key[known] = MAXK
    nw = len(c) - W + 1
    if nw <= 0:
        return np.zeros(0, np.uint64)
    bi = np.arange(nw)
    bk = key[:nw].copy()
    for t in range(1, W):
        k2 = key[t:t + nw]
        better = k2 < bk
        bk = np.where(better, k2, bk)
        bi = np.where(better, bi + t, bi)
    bi = np.unique(bi)
    bi = bi[~known[bi]]
    return np.unique(c[bi])


def build(text: bytes, shared: bytes) -> bytes:
    S = _parse(shared)
    buf = np.frombuffer(text, dtype=np.uint8)
    out = np.zeros(S["bits"], dtype=bool)
    base = HEADER * 8
    rest = None
    for n in NS:
        codes = np.unique(codes_of(text, n))
        if n in S["per"]:
            cs, bs = S["per"][n]
            ind = _isin(cs, codes)
            if ind.any():
                out[base + bs[np.searchsorted(cs, codes[ind])]] = True
        else:
            ind = np.zeros(len(codes), bool)
    rest = _minimizers(codes_of(text, N), S)
    pos = ((rest * np.uint64(H)) >> np.uint64(32)) % np.uint64(S["bloom"])
    out[base + S["nd"] + pos.astype(np.int64)] = True
    b = np.packbits(out, bitorder="little")
    b[:HEADER] = np.frombuffer(bytes(_header(buf)), np.uint8)
    return b.tobytes()


# ---------------------------------------------------------------- query

def _plan(query, S):
    L = len(query)
    runs = []
    i = 0
    while i < L:
        j = i
        while j < L and query[j] == query[i]:
            j += 1
        runs.append((i, j))
        i = j
    best = {}
    for a, b in runs:
        k = RUN_CHARS.find(query[a:a + 1])
        if k >= 0:
            best[k] = max(best.get(k, 0), b - a)
    run_checks = list(best.items())
    masks = []
    for ch in set(query):
        k = RUN_CHARS.find(bytes([ch]))
        if k < 0:
            masks.append((BYTESET + (ch >> 3), 1, 1 << (ch & 7)))
    for a, b in runs:
        if a == 0 or query[a - 1] != 10:
            continue
        if query[a] in (32, 9):
            tab = query[a] == 9
            ln, exact = b - a, b < L
        else:
            tab, ln, exact = False, 0, True
        cap = 15 if tab else 63
        off = len(RUN_CHARS) + (8 if tab else 0)
        nb = 2 if tab else 8
        if exact and ln < cap:
            m = 1 << ln
        else:
            m = ((1 << (cap + 1)) - 1) ^ ((1 << min(ln, cap)) - 1)
        masks.append((off, nb, m))
    base = HEADER * 8
    dic_bits = set()
    for n, dm in S["dicmap"].items():
        for i in range(L - n + 1):
            r = dm.get(int.from_bytes(query[i:i + n], "little"))
            if r is not None:
                dic_bits.add(r)
    bloom_bits = set()
    dm4 = S["dicmap"].get(N, {})
    keys = []
    for i in range(L - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        known = code in S["stopset"] or code in dm4
        keys.append((0xFFFFFFFFFFFFFFFF if known else (code * H) % (1 << 64), known, code))
    sel = set()
    if W <= 1:
        sel = {code for _, known, code in keys if not known}
    else:
        for j in range(len(keys) - W + 1):
            b = j
            for t in range(1, W):
                if keys[j + t][0] < keys[b][0]:
                    b = j + t
            if not keys[b][1]:
                sel.add(keys[b][2])
    for code in sel:
        bloom_bits.add(base + S["nd"] + ((((code * H) % (1 << 64)) >> 32) % S["bloom"]))
    bits = sorted(bloom_bits) + [base + r for r in sorted(dic_bits, reverse=True)]
    return run_checks, masks, [(p >> 3, 1 << (p & 7)) for p in bits]


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    S = _parse(shared)
    plan = S["qcache"].get(query)
    if plan is None:
        plan = _plan(query, S)
        S["qcache"][query] = plan
    runs, masks, bits = plan
    for byte, bit in bits:
        if not summary[byte] & bit:
            return False
    for k, ln in runs:
        v = summary[k]
        if v < ln and v != 255:
            return False
    for off, nb, m in masks:
        if not int.from_bytes(summary[off:off + nb], "little") & m:
            return False
    return True
