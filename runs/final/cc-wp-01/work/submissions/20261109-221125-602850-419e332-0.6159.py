"""Partition summary: exact presence bits for a learned dictionary of frequent n-grams
(Rice-coded per document-frequency band) plus a Bloom filter over the remaining 4-grams."""
import math
import zlib

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 20
LENS = (4, 5, 6, 7, 8)
# minimum document frequency for a gram of each length to enter the dictionary
THETA = {4: 0.6, 5: 0.9, 6: 0.8, 7: 0.9, 8: 0.8}
BAND_EDGES = (0.97, 0.9, 0.8, 0.65, 0.5, 0.35, 0.2, 0.1, 0.05, 0.02, 0.0)
BLOOM_N = 4
CONST = 0x9E3779B97F4A7C15
CONST2 = 0xC2B2AE3D27D4EB4F
M64 = (1 << 64) - 1


def codes_of(buf, n):
    if isinstance(buf, (bytes, bytearray)):
        buf = np.frombuffer(buf, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return c


def train(partitions) -> bytes:
    per_len = {n: [] for n in LENS}
    count = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        count += 1
        buf = np.frombuffer(text, dtype=np.uint8)
        for n in LENS:
            per_len[n].append(np.unique(codes_of(buf, n)))
        if count % 50 == 0:  # compact to bound memory
            for n in LENS:
                per_len[n] = [_merge(per_len[n])]
    entries = []  # (df, n, code)
    for n in LENS:
        g, c = _merge(per_len[n], final=True)
        df = c / count
        keep = df >= THETA[n]
        entries.append((df[keep], np.full(keep.sum(), n), g[keep]))
        per_len[n] = None
    df = np.concatenate([e[0] for e in entries])
    ns = np.concatenate([e[1] for e in entries])
    gs = np.concatenate([e[2] for e in entries])
    out = bytearray()
    bands = []
    hi = 1.01
    for lo in BAND_EDGES:
        sel = (df >= lo) & (df < hi)
        hi = lo
        band = []
        for n in LENS:
            codes = np.sort(gs[sel & (ns == n)])
            band.append(codes)
        bands.append(band)
    out += len(bands).to_bytes(2, "little")
    for band in bands:
        for n, codes in zip(LENS, band):
            out += len(codes).to_bytes(4, "little")
            b = codes.astype("<u8").view(np.uint8).reshape(-1, 8)[:, :n]
            out += b.tobytes()
    return zlib.compress(bytes(out), 9)


def _merge(lst, final=False):
    if not lst:
        return (np.zeros(0, np.uint64), np.zeros(0, np.int64)) if final else (np.zeros(0, np.uint64), np.zeros(0, np.int64))
    gs, cs = [], []
    for x in lst:
        if isinstance(x, tuple):
            gs.append(x[0]); cs.append(x[1])
        else:
            gs.append(x); cs.append(np.ones(len(x), np.int64))
    g = np.concatenate(gs); c = np.concatenate(cs)
    order = np.argsort(g, kind="stable")
    g = g[order]; c = c[order]
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    return g[starts], np.add.reduceat(c, starts)


_SHARED = {}


def _parse(shared):
    """-> list of bands; each band list of (n, sorted codes array); plus total size."""
    got = _SHARED.get(shared)
    if got is not None:
        return got
    raw = zlib.decompress(shared) if shared else b""
    bands = []
    pos = 2
    nb = int.from_bytes(raw[0:2], "little") if raw else 0
    for _ in range(nb):
        band = []
        for n in LENS:
            cnt = int.from_bytes(raw[pos:pos + 4], "little"); pos += 4
            b = np.frombuffer(raw[pos:pos + cnt * n], dtype=np.uint8).reshape(cnt, n); pos += cnt * n
            codes = np.zeros(cnt, np.uint64)
            for j in range(n):
                codes |= b[:, j].astype(np.uint64) << np.uint64(8 * j)
            band.append((n, codes))
        bands.append(band)
    offsets = []
    total = 0
    for band in bands:
        offsets.append(total)
        total += sum(len(c) for _, c in band)
    dict4 = np.sort(np.concatenate([c for band in bands for n, c in band if n == BLOOM_N] or [np.zeros(0, np.uint64)]))
    info = {"bands": bands, "offsets": offsets, "total": total, "dict4": dict4, "lookup": None}
    _SHARED[shared] = info
    return info


def _lookup(info):
    if info["lookup"] is None:
        d = {}
        for band, off in zip(info["bands"], info["offsets"]):
            idx = off
            for n, codes in band:
                for c in codes.tolist():
                    d[c.to_bytes(n, "little")] = idx
                    idx += 1
        info["lookup"] = d
    return info["lookup"]


def _rice_encode(vals_gaps, k):
    q = vals_gaps >> k
    r = vals_gaps & ((1 << k) - 1)
    nbits_u = int(q.sum()) + len(q)
    u = np.zeros(nbits_u, dtype=np.uint8)
    u[np.cumsum(q + 1) - 1] = 1
    if k:
        rb = ((r[:, None] >> np.arange(k)) & 1).astype(np.uint8).ravel()
    else:
        rb = np.zeros(0, np.uint8)
    return np.concatenate([u, rb])


def _best_k(gaps):
    if len(gaps) == 0:
        return 0
    best = None
    for k in range(0, 20):
        cost = int((gaps >> k).sum()) + len(gaps) * (1 + k)
        if best is None or cost < best[0]:
            best = (cost, k)
    return best[1]


def build(text: bytes, shared: bytes) -> bytes:
    budget = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    info = _parse(shared)
    buf = np.frombuffer(text, dtype=np.uint8)
    present_codes = {n: np.unique(codes_of(buf, n)) for n in LENS}
    header = bytearray()
    bits = []
    nbits = 0
    for band in info["bands"]:
        pres = np.concatenate([np.isin(codes, present_codes[n], assume_unique=True) for n, codes in band]) if band else np.zeros(0, bool)
        size = len(pres)
        npres = int(pres.sum())
        if npres <= size - npres:
            mode, idx = 0, np.flatnonzero(pres)
        else:
            mode, idx = 1, np.flatnonzero(~pres)
        gaps = np.diff(np.r_[-1, idx]).astype(np.int64) - 1
        k = _best_k(gaps)
        enc = _rice_encode(gaps, k)
        bits.append(enc)
        nbits += len(enc)
        header += (len(idx) | (mode << 23)).to_bytes(3, "little") + bytes([k])
    # Bloom over 4-grams not in dictionary
    c4 = present_codes[BLOOM_N]
    d4 = info["dict4"]
    if len(d4):
        c4 = c4[~np.isin(c4, d4, assume_unique=True)]
    UNKNOWN = (1 << 23) - 1
    last = len(bits) - 1
    while last >= 0 and len(header) + 3 + (nbits + 7) // 8 > budget - 64:
        nbits -= len(bits[last])
        bits[last] = np.zeros(0, np.uint8)
        header[4 * last:4 * last + 4] = UNKNOWN.to_bytes(3, "little") + bytes([0])
        last -= 1
    exact = np.packbits(np.concatenate(bits) if bits else np.zeros(0, np.uint8), bitorder="little").tobytes()
    head = len(header) + 3
    room = budget - head - len(exact)
    if room < 0:
        raise ValueError("over budget")  # TODO: drop bands
    m = room * 8
    nk = 1
    if len(c4) and m:
        nk = max(1, min(8, int(round(m / len(c4) * math.log(2)))))
    bloom = np.zeros(m, dtype=bool)
    if m:
        h = c4 * np.uint64(CONST)
        for j in range(nk):
            pos = (h >> np.uint64(32)) % np.uint64(m)
            bloom[pos.astype(np.int64)] = True
            h = h * np.uint64(CONST2) + np.uint64(j + 1)
    return bytes(header) + len(exact).to_bytes(2, "little") + bytes([nk]) + exact + np.packbits(bloom, bitorder="little").tobytes()


_DEC = {}
_Q = {}


def _decode(summary, info):
    nb = len(info["bands"])
    absent = np.zeros(info["total"], dtype=bool)
    hdr = summary[:4 * nb]
    elen = int.from_bytes(summary[4 * nb:4 * nb + 2], "little")
    nk = summary[4 * nb + 2]
    ebits = np.unpackbits(np.frombuffer(summary, dtype=np.uint8, count=elen, offset=4 * nb + 3), bitorder="little")
    pos = 0
    for b in range(nb):
        v = int.from_bytes(hdr[4 * b:4 * b + 3], "little")
        k = hdr[4 * b + 3]
        cnt = v & ((1 << 23) - 1)
        mode = v >> 23
        off = info["offsets"][b]
        size = (info["offsets"][b + 1] if b + 1 < nb else info["total"]) - off
        if cnt == (1 << 23) - 1:
            continue  # band not stored: nothing certified absent
        if cnt:
            ones = np.flatnonzero(ebits[pos:])[:cnt]
            q = np.diff(np.r_[-1, ones]) - 1
            pos += int(ones[-1]) + 1
            if k:
                rb = ebits[pos:pos + cnt * k].reshape(cnt, k).astype(np.int64)
                r = (rb << np.arange(k)).sum(1)
                pos += cnt * k
            else:
                r = 0
            gaps = (q << k) + r
            idx = np.cumsum(gaps + 1) - 1
        else:
            idx = np.zeros(0, np.int64)
        if mode == 0:  # idx are present
            seg = np.ones(size, bool); seg[idx] = False
        else:
            seg = np.zeros(size, bool); seg[idx] = True
        absent[off:off + size] = seg
    bloom = summary[4 * nb + 3 + elen:]
    return np.packbits(absent, bitorder="little").tobytes(), bloom, nk


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    info = _SHARED.get(shared) or _parse(shared)
    dec = _DEC.get(summary)
    if dec is None:
        dec = _decode(summary, info)
        _DEC[summary] = dec
    absent, bloom, nk = dec
    qi = _Q.get(query)
    if qi is None:
        lk = _lookup(info)
        idxs = []
        codes = []
        for n in LENS:
            for i in range(len(query) - n + 1):
                j = lk.get(query[i:i + n])
                if j is not None:
                    idxs.append(j)
                elif n == BLOOM_N:
                    codes.append(int.from_bytes(query[i:i + n], "little"))
        qi = (idxs, codes)
        _Q[query] = qi
    idxs, codes = qi
    for j in idxs:
        if (absent[j >> 3] >> (j & 7)) & 1:
            return False
    m = len(bloom) * 8
    if m and codes:
        for c in codes:
            h = (c * CONST) & M64
            for t in range(nk):
                p = (h >> 32) % m
                if not (bloom[p >> 3] >> (p & 7)) & 1:
                    return False
                h = (h * CONST2 + t + 1) & M64
    return True
