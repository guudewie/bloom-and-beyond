# EVOLVE-BLOCK-START
import math
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 20
LOW4 = 0.15
HI = 0.9
D4 = 12000
D6 = 10000
D8 = 8000
HI6 = 0.85
C1 = 0x9E3779B97F4A7C15
NS = (4, 6, 8)


def codes_of(data, n):
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return c


def _merge(g, c, parts):
    allg = np.concatenate([g] + parts)
    allc = np.concatenate([c] + [np.ones(len(p), dtype=np.int64) for p in parts])
    ug, inv = np.unique(allg, return_inverse=True)
    return ug, np.bincount(inv, weights=allc).astype(np.int64)


def train(partitions) -> bytes:
    st = {n: [np.zeros(0, np.uint64), np.zeros(0, np.int64), []] for n in NS}
    ns = 0
    for i, t in enumerate(partitions):
        if i % STEP:
            continue
        ns += 1
        for n in NS:
            s = st[n]
            s[2].append(np.unique(codes_of(t, n)))
            if len(s[2]) >= 25:
                s[0], s[1] = _merge(s[0], s[1], s[2])
                s[2] = []
                k = s[1] >= 2
                s[0], s[1] = s[0][k], s[1][k]
    for n in NS:
        s = st[n]
        if s[2]:
            s[0], s[1] = _merge(s[0], s[1], s[2])
    g, c = st[4][0], st[4][1]
    hi = math.ceil(HI * ns)
    stop = np.sort(g[c >= hi])
    m = (c >= math.ceil(LOW4 * ns)) & (c < hi)
    mg, mc = g[m], c[m]
    if len(mg) > D4:
        mg = mg[np.argsort(-mc, kind="stable")[:D4]]
    d4 = np.sort(mg)
    out = [stop, d4]
    for n, D in ((6, D6), (8, D8)):
        g, c = st[n][0], st[n][1]
        k = (c <= HI6 * ns) & (c >= 3)
        g, c = g[k], c[k]
        if len(g) > D:
            g = g[np.argsort(-c, kind="stable")[:D]]
        out.append(np.sort(g))
    head = np.array([len(x) for x in out], dtype="<u8")
    return np.concatenate([head] + [x.astype("<u8") for x in out]).astype("<u8").tobytes()


def _layout(shared):
    arr = np.frombuffer(shared, dtype="<u8")
    e = np.zeros(0, dtype=np.uint64)
    if len(arr) < 4:
        tabs = [e, e, e, e]
    else:
        ls = [int(x) for x in arr[:4]]
        tabs, p = [], 4
        for l in ls:
            tabs.append(arr[p:p + l]); p += l
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    nb = [(len(t) + 7) // 8 for t in tabs[1:]]
    size = (total - sum(nb)) * 8
    return tabs, nb, size


def _find(codes, table):
    if len(table) == 0 or len(codes) == 0:
        return np.zeros(len(codes), bool), np.zeros(0, np.int64)
    at = np.minimum(np.searchsorted(table, codes), len(table) - 1)
    hit = table[at] == codes
    return hit, at[hit]


def build(text: bytes, shared: bytes) -> bytes:
    tabs, nb, size = _layout(shared)
    stop = tabs[0]
    out = []
    c4 = np.unique(codes_of(text, 4))
    h, _ = _find(c4, stop)
    c4 = c4[~h]
    rest = None
    for k, n in enumerate(NS):
        codes = c4 if n == 4 else np.unique(codes_of(text, n))
        h, idx = _find(codes, tabs[1 + k])
        b = np.zeros(nb[k] * 8, bool)
        b[idx] = True
        out.append(np.packbits(b, bitorder="little").tobytes())
        if n == 4:
            rest = codes[~h]
    bits = np.zeros(size, bool)
    if len(rest):
        pos = ((rest * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
        bits[pos.astype(np.int64)] = True
    return b"".join(out) + np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    c = _CACHE.get(shared)
    if c is None:
        tabs, nb, size = _layout(shared)
        offs = [0, nb[0], nb[0] + nb[1]]
        c = (frozenset(tabs[0].tolist()),
             [{g: i for i, g in enumerate(t.tolist())} for t in tabs[1:]],
             offs, sum(nb), size)
        _CACHE[shared] = c
    stop, dics, offs, off, size = c
    L = len(query)
    for k in (2, 1):
        n = NS[k]
        d, o = dics[k], offs[k]
        for i in range(L - n + 1):
            j = d.get(int.from_bytes(query[i:i + n], "little"))
            if j is not None and not (summary[o + (j >> 3)] >> (j & 7)) & 1:
                return False
    d = dics[0]
    for i in range(L - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        j = d.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        p = (((code * C1) % (1 << 64)) >> 32) % size
        if not (summary[off + (p >> 3)] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END