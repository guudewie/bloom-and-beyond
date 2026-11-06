# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 2
N = 4
THRESHOLD = 0.82
VOCAB = 24000
HC = 0x9E3779B97F4A7C15
M64 = (1 << 64) - 1


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _merge(g, c, pend):
    pg = np.concatenate(pend)
    pu, pc = np.unique(pg, return_counts=True)
    allg = np.concatenate([g, pu])
    allc = np.concatenate([c, pc.astype(np.int64)])
    u, inv = np.unique(allg, return_inverse=True)
    cnt = np.bincount(inv.ravel(), weights=allc).astype(np.int64)
    return u, cnt


def train(partitions) -> bytes:
    g = np.zeros(0, dtype=np.uint64)
    c = np.zeros(0, dtype=np.int64)
    pend = []
    nsamp = 0
    for i, text in enumerate(partitions):
        if i % STEP != 0:
            continue
        u = np.unique(codes_of(text))
        if len(u) == 0:
            continue
        nsamp += 1
        pend.append(u)
        if len(pend) >= 40:
            g, c = _merge(g, c, pend)
            pend = []
    if pend:
        g, c = _merge(g, c, pend)
    if nsamp == 0:
        return b""
    cut = math.ceil(THRESHOLD * nsamp)
    stop_mask = c >= cut
    stop = g[stop_mask]
    rg = g[~stop_mask]
    rc = c[~stop_mask]
    d = rc / float(nsamp)
    score = d * (1.0 - d)
    order = np.argsort(-score, kind="stable")[:VOCAB]
    vocab = np.sort(rg[order])
    head = np.array([len(stop)], dtype="<u4").tobytes()
    return head + stop.astype("<u4").tobytes() + vocab.astype("<u4").tobytes()


def parse(shared: bytes):
    if len(shared) < 4:
        return np.zeros(0, np.uint64), np.zeros(0, np.uint64)
    ns = int(np.frombuffer(shared[:4], dtype="<u4")[0])
    arr = np.frombuffer(shared[4:], dtype="<u4").astype(np.uint64)
    return arr[:ns], arr[ns:]


def layout(shared: bytes, nvocab: int):
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    return size, size - nvocab


def build(text: bytes, shared: bytes = b"") -> bytes:
    stop, vocab = parse(shared)
    size, rest = layout(shared, len(vocab))
    codes = np.unique(codes_of(text))
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        if len(stop):
            at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
            codes = codes[stop[at] != codes]
        if len(vocab) and len(codes):
            at = np.minimum(np.searchsorted(vocab, codes), len(vocab) - 1)
            inv = vocab[at] == codes
            bits[at[inv]] = True
            codes = codes[~inv]
        if len(codes):
            pos = ((codes * np.uint64(HC)) >> np.uint64(32)) % np.uint64(rest)
            bits[len(vocab) + pos.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes = b"") -> bool:
    if len(query) < N:
        return True
    if shared not in _CACHE:
        _CACHE.clear()
        stop, vocab = parse(shared)
        sset = frozenset(stop.tolist())
        vmap = {c: i for i, c in enumerate(vocab.tolist())}
        size, rest = layout(shared, len(vocab))
        _CACHE[shared] = (sset, vmap, len(vocab), rest)
    sset, vmap, nv, rest = _CACHE[shared]
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in sset:
            continue
        idx = vmap.get(code)
        if idx is None:
            idx = nv + ((((code * HC) & M64) >> 32) % rest)
        if not (summary[idx >> 3] >> (idx & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END
