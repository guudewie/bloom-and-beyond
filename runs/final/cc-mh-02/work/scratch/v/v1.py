import math
import numpy as np

BUDGET = 6250
PARTS = 6926
STEP = 20
# dictionary: n -> (lo, hi) df range stored as exact bitmap
DSPEC = {6: (0.2, 0.9), 10: (0.2, 0.9), 16: (0.2, 0.9)}
# bloom: n -> stop threshold (grams with df>=lo of DSPEC excluded unless in D)
BSPEC = {4: 0.9}
KB = 2
P64 = np.uint64(0x100000001B3)
C1 = np.uint64(0xBF58476D1CE4E5B9)
C2 = np.uint64(0x94D049BB133111EB)
MASK = (1 << 64) - 1


def hashes(buf, n):
    w = len(buf) - n + 1
    if w <= 0:
        return np.zeros(0, np.uint64)
    c = np.full(w, n, dtype=np.uint64)
    for j in range(n):
        c = c * P64 + buf[j:j + w].astype(np.uint64)
    c ^= c >> np.uint64(31)
    c *= C1
    c ^= c >> np.uint64(29)
    c *= C2
    c ^= c >> np.uint64(32)
    return c


ALL_N = sorted(set(DSPEC) | set(BSPEC))


def train(partitions):
    acc = {n: [] for n in ALL_N}
    cnt = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        cnt += 1
        buf = np.frombuffer(text, np.uint8)
        for n in ALL_N:
            acc[n].append(np.unique(hashes(buf, n)))
    out = []
    for n in ALL_N:
        g, c = np.unique(np.concatenate(acc[n]), return_counts=True)
        acc[n] = None
        f = c / cnt
        lo, hi = DSPEC.get(n, (2.0, 2.0))
        dsel = g[(f >= lo) & (f < hi)]
        if n in BSPEC:
            ssel = g[(f >= BSPEC[n]) & ~((f >= lo) & (f < hi))]
        else:
            ssel = np.zeros(0, np.uint64)
        out.append((n, dsel, ssel))
    hdr = [len(out)]
    for n, a, b in out:
        hdr += [n, len(a), len(b)]
    body = b"".join(a.astype("<u8").tobytes() + b.astype("<u8").tobytes() for _, a, b in out)
    return np.array(hdr, "<u4").tobytes() + body


_PARSED = {}


def parse(shared):
    p = _PARSED.get(shared)
    if p is None:
        k = int(np.frombuffer(shared, "<u4", 1)[0])
        hdr = np.frombuffer(shared, "<u4", 1 + 3 * k)
        off = 4 * (1 + 3 * k)
        D = {}
        S = {}
        base = 0
        for t in range(k):
            n, la, lb = (int(x) for x in hdr[1 + 3 * t:4 + 3 * t])
            a = np.frombuffer(shared, "<u8", la, off); off += 8 * la
            b = np.frombuffer(shared, "<u8", lb, off); off += 8 * lb
            if la:
                D[n] = (a, base); base += la
            if n in BSPEC:
                S[n] = b
        budget_bits = (BUDGET - math.ceil(len(shared) / PARTS)) * 8
        p = (D, S, base, budget_bits - base, {})
        _PARSED[shared] = p
    return p


def lookup(arr, h):
    if len(arr) == 0:
        return np.zeros(len(h), bool), np.zeros(len(h), np.int64)
    at = np.minimum(np.searchsorted(arr, h), len(arr) - 1)
    return arr[at] == h, at


def bpos(h, nb):
    out = []
    for k in range(KB):
        x = h * np.uint64(0x9E3779B97F4A7C15 + 2 * k) if k else h
        x = x ^ (x >> np.uint64(33))
        out.append((x % np.uint64(nb)).astype(np.int64))
    return out


def build(text, shared):
    D, S, nd, nb, _ = parse(shared)
    buf = np.frombuffer(text, np.uint8)
    bits = np.zeros(nd + nb, bool)
    for n in ALL_N:
        h = np.unique(hashes(buf, n))
        if n in D:
            arr, base = D[n]
            m, at = lookup(arr, h)
            bits[base + at[m]] = True
            h = h[~m]
        if n in BSPEC:
            m, _ = lookup(S[n], h)
            h = h[~m]
            for pos in bpos(h, nb):
                bits[nd + pos] = True
    return np.packbits(bits, bitorder="little").tobytes()


def may_contain(summary, query, shared):
    D, S, nd, nb, qc = parse(shared)
    pos = qc.get(query)
    if pos is None:
        buf = np.frombuffer(query, np.uint8)
        req = []
        for n in ALL_N:
            h = np.unique(hashes(buf, n))
            if not len(h):
                continue
            if n in D:
                arr, base = D[n]
                m, at = lookup(arr, h)
                req += (base + at[m]).tolist()
                h = h[~m]
            if n in BSPEC:
                m, _ = lookup(S[n], h)
                h = h[~m]
                ps = bpos(h, nb)
                # a gram is absent if any of its KB bits is 0: group per gram
                for p in ps:
                    req += (nd + p).tolist()
        pos = qc[query] = sorted(set(req))
    for r in pos:
        if not (summary[r >> 3] >> (r & 7)) & 1:
            return False
    return True
