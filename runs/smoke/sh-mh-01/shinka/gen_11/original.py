# EVOLVE-BLOCK-START
import math

import numpy as np

N = 4
STEP = 5
GBITS = 23                      # global bloom: 2^23 bits = 1 MiB
GBYTES = (1 << GBITS) // 8
VOCAB = 48400                   # exact bitmap bits per partition (6050 bytes)
HC = 0x9E3779B97F4A7C15
M64 = (1 << 64) - 1


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _gpos(codes):
    return ((codes * np.uint64(HC)) >> np.uint64(64 - GBITS)).astype(np.int64)


def _merge(g1, c1, g2, c2):
    allg = np.concatenate([g1, g2])
    allc = np.concatenate([c1, c2])
    u, inv = np.unique(allg, return_inverse=True)
    cnt = np.bincount(inv, weights=allc).astype(np.int64)
    return u, cnt


def train(partitions) -> bytes:
    bloom = np.zeros(1 << GBITS, dtype=bool)
    g = np.zeros(0, dtype=np.uint64)
    c = np.zeros(0, dtype=np.int64)
    pend = []
    nsamp = 0
    for i, text in enumerate(partitions):
        codes = codes_of(text)
        if len(codes) == 0:
            continue
        u = np.unique(codes)
        bloom[_gpos(u)] = True
        if i % STEP == 0:
            nsamp += 1
            pend.append(u)
            if len(pend) >= 60:
                pg = np.concatenate(pend)
                pu, pc = np.unique(pg, return_counts=True)
                g, c = _merge(g, c, pu, pc.astype(np.int64))
                pend = []
    if pend:
        pg = np.concatenate(pend)
        pu, pc = np.unique(pg, return_counts=True)
        g, c = _merge(g, c, pu, pc.astype(np.int64))
    if len(g) and nsamp:
        d = c / float(nsamp)
        score = d * (1.0 - d)
        if len(g) > VOCAB:
            idx = np.argpartition(-score, VOCAB - 1)[:VOCAB]
        else:
            idx = np.arange(len(g))
        vocab = np.sort(g[idx])
    else:
        vocab = np.zeros(0, dtype=np.uint64)
    out = np.packbits(bloom, bitorder="little").tobytes()
    return out + vocab.astype("<u4").tobytes()


def build(text: bytes, shared: bytes) -> bytes:
    bits = np.zeros(VOCAB, dtype=bool)
    vocab = np.frombuffer(shared[GBYTES:], dtype="<u4").astype(np.uint64)
    codes = codes_of(text)
    if len(vocab) and len(codes):
        u = np.unique(codes)
        at = np.minimum(np.searchsorted(vocab, u), len(vocab) - 1)
        hit = vocab[at] == u
        bits[at[hit]] = True
    return np.packbits(bits, bitorder="little").tobytes()


_STATE = {}


def _get(shared):
    st = _STATE.get(shared)
    if st is None:
        if len(_STATE) > 2:
            _STATE.clear()
        vocab = np.frombuffer(shared[GBYTES:], dtype="<u4").tolist()
        st = (shared[:GBYTES], {v: i for i, v in enumerate(vocab)}, {})
        _STATE[shared] = st
    return st


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if len(query) < N or len(shared) < GBYTES:
        return True
    bloom, vmap, qcache = _get(shared)
    checks = qcache.get(query)
    if checks is None:
        res = []
        for i in range(len(query) - N + 1):
            code = int.from_bytes(query[i:i + N], "little")
            p = ((code * HC) & M64) >> (64 - GBITS)
            if not (bloom[p >> 3] >> (p & 7)) & 1:
                res = None
                break
            idx = vmap.get(code)
            if idx is not None:
                res.append((idx >> 3, 1 << (idx & 7)))
        if len(qcache) > 5000:
            qcache.clear()
        checks = res if res is not None else False
        qcache[query] = checks
    if checks is False:
        return False
    for b, m in checks:
        if not summary[b] & m:
            return False
    return True
# EVOLVE-BLOCK-END
