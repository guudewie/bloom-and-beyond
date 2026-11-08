# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.97
C1 = 0x9E3779B97F4A7C15
MASK64 = (1 << 64) - 1
TAILMARK = 1 << 40


def codes_of(data: bytes, n=N) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


VOCAB = 24000


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    isstop = counts >= math.ceil(THRESHOLD * len(sampled))
    stop = np.sort(grams[isstop]).astype("<u4")
    rest, rc = grams[~isstop], counts[~isstop]
    order = np.argsort(-rc, kind="stable")[:VOCAB]
    vocab = np.sort(rest[order]).astype("<u4")
    header = np.array([len(stop), len(vocab)], dtype="<u4")
    return header.tobytes() + stop.tobytes() + vocab.tobytes()


def _parse(shared):
    h = np.frombuffer(shared[:8], dtype="<u4")
    ns, nv = int(h[0]), int(h[1])
    stop = np.frombuffer(shared[8:8 + 4 * ns], dtype="<u4").astype(np.uint64)
    vocab = np.frombuffer(shared[8 + 4 * ns:8 + 4 * (ns + nv)], dtype="<u4").astype(np.uint64)
    return stop, vocab


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0 or len(codes) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    stop, vocab = _parse(shared)
    vbits = ((len(vocab) + 7) // 8) * 8
    size = total - vbits
    bits = np.zeros(total, dtype=bool)
    c4 = codes_of(text, 4)
    u4 = np.unique(c4)
    isstop, _ = _member(stop, u4)
    u4 = u4[~isstop]
    isv, at = _member(vocab, u4)
    bits[at[isv]] = True
    rare = u4[~isv]
    if len(rare):
        c5 = np.unique(codes_of(text, 5))
        lead = c5 & np.uint64(0xFFFFFFFF)
        isr, _ = _member(rare, lead)
        items = c5[isr]
        # last 4-gram of text has no successor
        if len(c4):
            last = int(c4[-1])
            ir, _ = _member(rare, np.array([last], dtype=np.uint64))
            if ir[0]:
                items = np.concatenate([items, np.array([last | TAILMARK], dtype=np.uint64)])
        positions = ((items * np.uint64(C1)) >> np.uint64(32)) % np.uint64(size)
        bits[vbits + positions.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


_STOP_SETS = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        stop, vocab = _parse(shared)
        vl = vocab.tolist()
        _STOP_SETS[shared] = (frozenset(stop.tolist()), {c: i for i, c in enumerate(vl)},
                              ((len(vl) + 7) // 8) * 8)
    stop, vmap, vbits = _STOP_SETS[shared]
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    size = total - vbits
    L = len(query)
    for i in range(L - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        idx = vmap.get(code)
        if idx is not None:
            if not (summary[idx >> 3] >> (idx & 7)) & 1:
                return False
            continue
        if i + 5 <= L:
            c5 = int.from_bytes(query[i:i + 5], "little")
            position = vbits + ((((c5 * C1) & MASK64) >> 32) % size)
            if not (summary[position >> 3] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END