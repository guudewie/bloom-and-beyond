# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
STOP4 = 0.40
V3 = 12000
C1 = 0x9E3779B97F4A7C15


def grams(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    s3, s4 = [], []
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        s3.append(np.unique(grams(text, 3)))
        s4.append(np.unique(grams(text, 4)))
    n = len(s3)
    g3, c3 = np.unique(np.concatenate(s3), return_counts=True)
    del s3
    f = c3 / max(n, 1)
    ok = (f >= 0.03) & (f <= 0.92)
    g3, f = g3[ok], f[ok]
    order = np.argsort(np.abs(f - 0.5), kind="stable")[:V3]
    vocab = np.sort(g3[order]).astype("<u4")
    g4, c4 = np.unique(np.concatenate(s4), return_counts=True)
    del s4
    stop = np.sort(g4[c4 >= math.ceil(STOP4 * n)]).astype("<u4")
    header = np.array([len(vocab), len(stop)], dtype="<u4")
    return header.tobytes() + vocab.tobytes() + stop.tobytes()


def _parse(shared):
    h = np.frombuffer(shared[:8], dtype="<u4")
    nv, ns = int(h[0]), int(h[1])
    vocab = np.frombuffer(shared[8:8 + 4 * nv], dtype="<u4").astype(np.uint64)
    stop = np.frombuffer(shared[8 + 4 * nv:8 + 4 * (nv + ns)], dtype="<u4").astype(np.uint64)
    return vocab, stop


def _member(arr, codes):
    if len(arr) == 0 or len(codes) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
    return arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    vocab, stop = _parse(shared)
    vbits = ((len(vocab) + 7) // 8) * 8
    size = total - vbits
    bits = np.zeros(total, dtype=bool)
    c3 = np.unique(grams(text, 3))
    isv, at = _member(vocab, c3)
    bits[at[isv]] = True
    c4 = np.unique(grams(text, 4))
    iss, _ = _member(stop, c4)
    other = c4[~iss]
    pos = ((other * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
    bits[vbits + pos.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        vocab, stop = _parse(shared)
        vl = vocab.tolist()
        _CACHE[shared] = ({c: i for i, c in enumerate(vl)}, frozenset(stop.tolist()),
                          ((len(vl) + 7) // 8) * 8)
    vmap, stop, vbits = _CACHE[shared]
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    size = total - vbits
    L = len(query)
    for i in range(L - 2):
        idx = vmap.get(int.from_bytes(query[i:i + 3], "little"))
        if idx is not None and not (summary[idx >> 3] >> (idx & 7)) & 1:
            return False
    for i in range(L - 3):
        code = int.from_bytes(query[i:i + 4], "little")
        if code in stop:
            continue
        p = vbits + ((((code * C1) % (1 << 64)) >> 32) % size)
        if not (summary[p >> 3] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END