import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 4
N = 4
STOP_T = 0.99
B = 28000
M = 40000
CAND = 3000

C = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)) for i, t in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    n = len(sampled)
    stop_mask = counts >= math.ceil(STOP_T * n)
    stop = grams[stop_mask]
    g, c = grams[~stop_mask], counts[~stop_mask]
    top = np.argsort(-c, kind="stable")[:M]          # by df desc
    top_g = g[top]
    srt = np.argsort(top_g)
    sg = top_g[srt]                                  # sorted grams
    rank_of_sorted = np.empty(len(top), np.int64)
    rank_of_sorted[srt] = np.arange(len(top))        # df-rank of each sorted gram
    pres = np.zeros((len(top), n), dtype=np.float32)  # indexed by df rank
    for j, u in enumerate(sampled):
        at = np.minimum(np.searchsorted(sg, u), len(sg) - 1)
        hit = sg[at] == u
        pres[rank_of_sorted[at[hit]], j] = 1.0
    bucket = np.zeros(len(top), np.int64)
    bucket[:B] = np.arange(B)
    occ = pres[:B].copy()
    rng = np.random.default_rng(1)
    for r in range(B, len(top)):
        cand = rng.integers(B // 2, B, size=CAND)
        ov = occ[cand] @ pres[r]
        k = int(np.argmin(ov + 0.01 * occ[cand].sum(1)))
        bk = int(cand[k])
        bucket[r] = bk
        np.maximum(occ[bk], pres[r], out=occ[bk])
    bk_sorted = bucket[rank_of_sorted]
    return (np.array([len(sg), B], "<u4").tobytes() + sg.astype("<u4").tobytes()
            + bk_sorted.astype("<u2").tobytes() + stop.astype("<u4").tobytes())


def parse(shared):
    h = np.frombuffer(shared, dtype="<u4", count=2)
    v = int(h[0])
    vocab = np.frombuffer(shared, dtype="<u4", count=v, offset=8).astype(np.uint64)
    bk = np.frombuffer(shared, dtype="<u2", count=v, offset=8 + 4 * v).astype(np.int64)
    stop = np.frombuffer(shared, dtype="<u4", offset=8 + 6 * v).astype(np.uint64)
    return vocab, bk, stop


def layout(shared):
    h = np.frombuffer(shared, dtype="<u4", count=2)
    v, nb = int(h[0]), int(h[1])
    vbytes = (nb + 7) // 8
    cost = math.ceil(len(shared) / PARTITIONS)
    return v, vbytes, BUDGET_BYTES - cost - vbytes


def build(text: bytes, shared: bytes) -> bytes:
    v, vbytes, bloom = layout(shared)
    vocab, bk, stop = parse(shared)
    codes = np.unique(codes_of(text))
    vbits = np.zeros(vbytes * 8, dtype=bool)
    at = np.minimum(np.searchsorted(vocab, codes), v - 1)
    inv = vocab[at] == codes
    vbits[bk[at[inv]]] = True
    rest = codes[~inv]
    if len(stop):
        at = np.minimum(np.searchsorted(stop, rest), len(stop) - 1)
        rest = rest[stop[at] != rest]
    size = bloom * 8
    bbits = np.zeros(size, dtype=bool)
    pos = ((rest * np.uint64(C)) >> np.uint64(32)) % np.uint64(size)
    bbits[pos.astype(np.int64)] = True
    return np.packbits(vbits, bitorder="little").tobytes() + np.packbits(bbits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        vocab, bk, stop = parse(shared)
        _CACHE[shared] = (dict(zip(vocab.tolist(), bk.tolist())), frozenset(stop.tolist()), layout(shared))
    vmap, stop, (v, vbytes, bloom) = _CACHE[shared]
    size = bloom * 8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        j = vmap.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
        elif code not in stop:
            p = (((code * C) % (1 << 64)) >> 32) % size
            if not (summary[vbytes + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
