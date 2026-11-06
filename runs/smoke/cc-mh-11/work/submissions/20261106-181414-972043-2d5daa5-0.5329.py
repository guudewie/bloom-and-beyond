import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 2
N = 4
V = 30000
T0 = 0.99
MUL = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    keys = np.zeros(0, dtype=np.uint64)
    cnts = np.zeros(0, dtype=np.int64)
    pend = []
    used = 0

    def merge():
        nonlocal keys, cnts, pend
        if not pend:
            return
        a = np.concatenate(pend + [keys])
        w = np.concatenate([np.ones(sum(len(p) for p in pend), dtype=np.int64), cnts])
        o = np.argsort(a, kind="stable")
        a = a[o]
        w = w[o]
        first = np.concatenate([[True], a[1:] != a[:-1]])
        idx = np.flatnonzero(first)
        keys = a[idx]
        cnts = np.add.reduceat(w, idx)
        pend = []

    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        used += 1
        pend.append(np.unique(codes_of(text)))
        if len(pend) >= 150:
            merge()
    merge()
    stop = keys[cnts >= math.ceil(T0 * used)]
    cand = np.flatnonzero(cnts < math.ceil(T0 * used))
    cand = cand[np.argsort(-cnts[cand], kind="stable")][:V]
    vocab = np.sort(keys[cand])
    head = np.array([len(stop), len(vocab)], dtype="<u4").tobytes()
    return head + stop.astype("<u4").tobytes() + vocab.astype("<u4").tobytes()


def _parse(shared):
    ns, nv = np.frombuffer(shared[:8], dtype="<u4")
    ns = int(ns); nv = int(nv)
    stop = np.frombuffer(shared[8:8 + 4 * ns], dtype="<u4").astype(np.uint64)
    vocab = np.frombuffer(shared[8 + 4 * ns:8 + 4 * (ns + nv)], dtype="<u4").astype(np.uint64)
    return stop, vocab


def _positions(codes, stop, vocab, size):
    out = np.full(len(codes), -1, dtype=np.int64)
    if len(vocab):
        i = np.minimum(np.searchsorted(vocab, codes), len(vocab) - 1)
        isv = vocab[i] == codes
        out[isv] = i[isv]
    else:
        isv = np.zeros(len(codes), dtype=bool)
    if len(stop):
        j = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        iss = stop[j] == codes
    else:
        iss = np.zeros(len(codes), dtype=bool)
    rest = ~isv & ~iss
    nb = size - len(vocab)
    out[rest] = len(vocab) + (((codes[rest] * np.uint64(MUL)) >> np.uint64(32)) % np.uint64(nb)).astype(np.int64)
    return out


def _size(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8


def build(text: bytes, shared: bytes) -> bytes:
    size = _size(shared)
    stop, vocab = _parse(shared)
    pos = _positions(np.unique(codes_of(text)), stop, vocab, size)
    bits = np.zeros(size, dtype=bool)
    bits[pos[pos >= 0]] = True
    return np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        stop, vocab = _parse(shared)
        _CACHE.clear()
        _CACHE[shared] = (frozenset(stop.tolist()), {int(c): i for i, c in enumerate(vocab.tolist())}, len(vocab), _size(shared))
    stop, vd, nv, size = _CACHE[shared]
    nb = size - nv
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        p = vd.get(code)
        if p is None:
            p = nv + (((code * MUL) % (1 << 64)) >> 32) % nb
        if not (summary[p >> 3] >> (p & 7)) & 1:
            return False
    return True
