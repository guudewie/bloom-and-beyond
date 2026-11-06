import math
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.9
DICT = 80000
MAXC = 25
BITS = 6050 * 8
C1 = 0x9E3779B97F4A7C15
SKIP = 0xFFFF


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _mix(x):
    x = x * np.uint64(C1)
    x ^= x >> np.uint64(29)
    x = x * np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(32)
    return x


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)) for i, t in enumerate(partitions) if i % STEP == 0]
    n = len(sampled)
    rng = np.random.default_rng(1)
    h1 = rng.integers(0, 2**62, n).astype(np.uint64)
    h2 = rng.integers(0, 2**62, n).astype(np.uint64)
    lens = np.array([len(s) for s in sampled])
    allg = np.concatenate(sampled)
    pid = np.repeat(np.arange(n), lens)
    del sampled
    order = np.argsort(allg, kind="stable")
    allg = allg[order]
    pid = pid[order]
    del order
    starts = np.flatnonzero(np.concatenate(([True], allg[1:] != allg[:-1])))
    grams = allg[starts]
    del allg
    counts = np.diff(np.append(starts, len(pid)))
    m1 = np.minimum.reduceat(h1[pid], starts)
    m2 = np.minimum.reduceat(h2[pid], starts)
    del pid
    stop = counts >= math.ceil(THRESHOLD * n)
    cand = np.flatnonzero(~stop & (counts >= 2) & (counts <= MAXC))
    cand = cand[np.argsort(-counts[cand], kind="stable")[:DICT]]
    sel = np.concatenate((np.flatnonzero(stop), cand))
    slots = _mix(m1[sel] ^ _mix(m2[sel])) % np.uint64(BITS)
    slots = slots.astype(np.uint64)
    slots[:int(stop.sum())] = SKIP
    g = grams[sel]
    o = np.argsort(g)
    return g[o].astype("<u8").tobytes() + slots[o].astype("<u2").tobytes()


def _split(shared):
    k = len(shared) // 10
    return (np.frombuffer(shared, dtype="<u8", count=k),
            np.frombuffer(shared, dtype="<u2", count=k, offset=8 * k))


def _size(shared):
    return BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)


def _slots(codes, g, s):
    """slot per code; SKIP for stop grams; hash fallback otherwise."""
    out = (_mix(codes) % np.uint64(BITS)).astype(np.int64)
    if len(g):
        at = np.minimum(np.searchsorted(g, codes), len(g) - 1)
        hit = g[at] == codes
        out[hit] = s[at[hit]].astype(np.int64)
    return out


def build(text: bytes, shared: bytes) -> bytes:
    g, s = _split(shared)
    codes = np.unique(codes_of(text))
    sl = _slots(codes, g, s)
    sl = sl[sl != SKIP]
    bits = np.zeros(BITS, dtype=bool)
    bits[sl] = True
    return np.packbits(bits, bitorder="little").tobytes()


_D = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _D:
        g, s = _split(shared)
        _D[shared] = dict(zip(g.tolist(), s.tolist()))
    d = _D[shared]
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        p = d.get(code)
        if p is None:
            p = (((code * C1) % (1 << 64)) >> 32) % BITS  # placeholder, replaced below
            p = _py_slot(code)
        elif p == SKIP:
            continue
        if not (summary[p >> 3] >> (p & 7)) & 1:
            return False
    return True


def _py_slot(code):
    M = (1 << 64) - 1
    x = (code * C1) & M
    x ^= x >> 29
    x = (x * 0xBF58476D1CE4E5B9) & M
    x ^= x >> 32
    return x % BITS
