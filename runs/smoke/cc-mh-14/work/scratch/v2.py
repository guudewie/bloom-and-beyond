import math
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 5
DICT = ((3, 0.02), (4, 0.3))       # (n, df threshold): grams with df >= t get an exact presence bit
BLOOM = (4,)                        # lengths whose non-dictionary grams go to the Bloom filter
CLASS_EDGES = (0.98, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.02, 0.01)
K = 1
B = 0x9E3779B97F4A7C15 | 1
M64 = (1 << 64) - 1
M32 = (1 << 32) - 1
SALT = 0x5851F42D4C957F2D


def hashes(data, n):
    a = np.frombuffer(data, np.uint8).astype(np.uint64)
    w = len(a) - n + 1
    if w <= 0:
        return np.zeros(0, np.uint64)
    h = np.full(w, n * SALT & M64, np.uint64)
    for j in range(n):
        h = h * np.uint64(B) + a[j:j + w] + np.uint64(1)
    h ^= h >> np.uint64(29)
    h *= np.uint64(0xBF58476D1CE4E5B9)
    h ^= h >> np.uint64(32)
    return h


def py_hash(q, n):
    h = n * SALT & M64
    for c in q:
        h = (h * B + c + 1) & M64
    h ^= h >> 29
    h = (h * 0xBF58476D1CE4E5B9) & M64
    h ^= h >> 32
    return h


def lengths():
    return sorted(set([n for n, _ in DICT]) | set(BLOOM))


# ---------------------------------------------------------------- train
def train(partitions):
    acc = {n: [] for n, _ in DICT}
    cnt = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        cnt += 1
        for n in acc:
            acc[n].append(np.unique((hashes(text, n) >> np.uint64(32)).astype(np.uint32)))
    fps, fs = [], []
    for n, t in DICT:
        g, c = np.unique(np.concatenate(acc[n]), return_counts=True)
        keep = c >= max(1, math.ceil(t * cnt))
        fps.append(g[keep]); fs.append(c[keep] / cnt)
        acc[n] = None
    fp = np.concatenate(fps); f = np.concatenate(fs)
    # a fingerprint may repeat across lengths (salted, so rare): keep the first
    fp, first = np.unique(fp, return_index=True)
    f = f[first]
    order = np.argsort(-f, kind="stable")
    fp = fp[order]; f = f[order]
    edges = [int(np.searchsorted(-f, -e, side="right")) for e in CLASS_EDGES]
    bounds = sorted(set([0] + edges + [len(fp)]))
    head = np.array([len(fp), len(bounds)] + bounds, dtype="<u4")
    # majority symbol per class: 1 if class mean f > .5
    maj = np.array([1 if (b1 > b0 and f[b0:b1].mean() > 0.5) else 0 for b0, b1 in zip(bounds[:-1], bounds[1:])], np.uint8)
    return head.tobytes() + maj.tobytes() + fp.astype("<u4").tobytes()


def parse(shared):
    D, nb = np.frombuffer(shared[:8], "<u4")
    bounds = np.frombuffer(shared[8:8 + 4 * nb], "<u4").astype(np.int64)
    off = 8 + 4 * nb
    maj = np.frombuffer(shared[off:off + nb - 1], np.uint8)
    off += nb - 1
    fp = np.frombuffer(shared[off:off + 4 * D], "<u4")
    return fp, bounds, maj


# ---------------------------------------------------------------- rice coding
def rice_k(nc, m):
    if m == 0:
        return 0
    return max(0, int(math.floor(math.log2(max(nc / m * 0.69, 1)))))


def write_varint(bits, v):
    while True:
        b = v & 0x7F
        v >>= 7
        byte = b | (0x80 if v else 0)
        bits.extend(((byte >> (7 - i)) & 1) for i in range(8))
        if not v:
            return


def encode_class(pos, nc):
    """pos: sorted positions of minority symbols within class of size nc -> list of bool arrays"""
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
    return un, rb


def build(text, shared):
    budget = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    fp, bounds, maj = parse(shared)
    D = len(fp)
    order = np.argsort(fp)
    sfp = fp[order]
    present = np.zeros(D, bool)
    bloom_h = []
    dict_lengths = set(n for n, _ in DICT)
    for n in lengths():
        h = np.unique(hashes(text, n))
        top = (h >> np.uint64(32)).astype(np.uint32)
        if n in dict_lengths and D:
            at = np.minimum(np.searchsorted(sfp, top), D - 1)
            hit = sfp[at] == top
            present[order[at[hit]]] = True
        else:
            hit = np.zeros(len(h), bool)
        if n in BLOOM:
            bloom_h.append(h[~hit])
    # encode classes
    parts = []
    for c in range(len(bounds) - 1):
        b0, b1 = bounds[c], bounds[c + 1]
        seg = present[b0:b1]
        minority = np.flatnonzero(seg != bool(maj[c]))
        parts.append((len(minority), encode_class(minority, b1 - b0)))
    # assemble: varints of (m+1) for each class (0 = unknown), then unary+rem streams
    def assemble(drop):
        bits = []
        for c, (m, _) in enumerate(parts):
            write_varint(bits, 0 if c in drop else m + 1)
        stream = [np.array(bits, np.uint8)]
        for c, (m, (un, rb)) in enumerate(parts):
            if c in drop:
                continue
            stream.append(un); stream.append(rb)
        return np.packbits(np.concatenate(stream)).tobytes()
    drop = set()
    sec = assemble(drop)
    # drop most expensive classes if over budget (keep at least 1/4 budget for bloom)
    while len(sec) + 2 > budget * 3 // 4:
        costs = [(len(un) + len(rb), c) for c, (m, (un, rb)) in enumerate(parts) if c not in drop]
        drop.add(max(costs)[1])
        sec = assemble(drop)
    nbloom = budget - 2 - len(sec)
    size = nbloom * 8
    bits = np.zeros(size, bool)
    if bloom_h:
        h = np.unique(np.concatenate(bloom_h))
        lo = h & np.uint64(M32)
        for C in (0, 0x9E3779B1, 0x85EBCA77)[:K]:
            x = lo if C == 0 else (lo * np.uint64(C)) & np.uint64(M32)
            bits[((x * np.uint64(size)) >> np.uint64(32)).astype(np.int64)] = True
    return len(sec).to_bytes(2, "little") + sec + np.packbits(bits, bitorder="little").tobytes()


# ---------------------------------------------------------------- query
_SHARED = {}
_SUMS = {}
_Q = {}


def shared_info(shared):
    s = _SHARED.get(shared)
    if s is None:
        fp, bounds, maj = parse(shared)
        index = {int(x): i for i, x in enumerate(fp.tolist())}
        cls = np.zeros(len(fp), np.int64)
        for c in range(len(bounds) - 1):
            cls[bounds[c]:bounds[c + 1]] = c
        s = _SHARED[shared] = (index, bounds, maj, cls)
    return s


def decode(summary, shared):
    index, bounds, maj, cls = shared_info(shared)
    ns = int.from_bytes(summary[:2], "little")
    bits = np.unpackbits(np.frombuffer(summary, np.uint8, ns, 2))
    nclass = len(bounds) - 1
    ms = []
    p = 0
    for c in range(nclass):
        v = 0; sh = 0
        while True:
            byte = int(np.packbits(bits[p:p + 8])[0]); p += 8
            v |= (byte & 0x7F) << sh; sh += 7
            if not byte & 0x80:
                break
        ms.append(v)
    D = int(bounds[-1])
    present = np.ones(D, bool)
    for c in range(nclass):
        if ms[c] == 0:
            continue
        m = ms[c] - 1
        b0, b1 = int(bounds[c]), int(bounds[c + 1])
        seg = np.full(b1 - b0, bool(maj[c]))
        if m:
            k = rice_k(b1 - b0, m)
            zeros = np.flatnonzero(bits[p:] == 0)[:m]
            q = np.diff(np.concatenate([[-1], zeros])) - 1
            p += int(zeros[-1]) + 1
            if k:
                rb = bits[p:p + m * k].reshape(m, k).astype(np.int64)
                r = rb @ (1 << np.arange(k - 1, -1, -1))
                p += m * k
            else:
                r = 0
            gaps = (q << k) | r
            pos = np.cumsum(gaps + 1) - 1
            seg[pos] = not maj[c]
        present[b0:b1] = seg
    bloom = summary[2 + ns:]
    return np.packbits(present, bitorder="little").tobytes(), bloom, len(bloom) * 8


def probes(query, shared):
    r = _Q.get(query)
    if r is None:
        index = shared_info(shared)[0]
        dict_lengths = set(n for n, _ in DICT)
        dp, bp = [], []
        for n in lengths():
            for i in range(len(query) - n + 1):
                h = py_hash(query[i:i + n], n)
                top = h >> 32
                j = index.get(top) if n in dict_lengths else None
                if j is not None:
                    dp.append((j >> 3, 1 << (j & 7)))
                elif n in BLOOM:
                    lo = h & M32
                    for C in (0, 0x9E3779B1, 0x85EBCA77)[:K]:
                        bp.append(lo if C == 0 else (lo * C) & M32)
        r = _Q[query] = (tuple(dict.fromkeys(dp)), tuple(dict.fromkeys(bp)))
    return r


def may_contain(summary, query, shared):
    dp, bp = probes(query, shared)
    s = _SUMS.get(summary)
    if s is None:
        s = _SUMS[summary] = decode(summary, shared)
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
