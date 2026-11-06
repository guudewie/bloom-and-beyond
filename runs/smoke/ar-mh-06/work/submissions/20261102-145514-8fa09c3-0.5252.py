import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 4
STOP_T = 0.99
V4 = 20000
V5 = 8000
C = 0x9E3779B97F4A7C15
TAG5 = 1 << 56


def codes_n(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    s4, s5 = [], []
    for i, t in enumerate(partitions):
        if i % STEP == 0:
            s4.append(np.unique(codes_n(t, 4)))
            s5.append(np.unique(codes_n(t, 5)) | np.uint64(TAG5))
    n = len(s4)
    g4, c4 = np.unique(np.concatenate(s4), return_counts=True)
    del s4
    g5, c5 = np.unique(np.concatenate(s5), return_counts=True)
    del s5
    stop_mask = c4 >= math.ceil(STOP_T * n)
    stop = g4[stop_mask]
    g4, c4 = g4[~stop_mask], c4[~stop_mask]
    v4 = g4[np.argsort(-c4, kind="stable")[:V4]]
    keep5 = c5 < math.ceil(STOP_T * n)
    g5, c5 = g5[keep5], c5[keep5]
    v5 = g5[np.argsort(-c5, kind="stable")[:V5]]
    vocab = np.sort(np.concatenate([v4, v5]))
    return (np.array([len(vocab)], "<u8").tobytes() + vocab.astype("<u8").tobytes()
            + stop.astype("<u8").tobytes())


def parse(shared):
    arr = np.frombuffer(shared, dtype="<u8")
    v = int(arr[0])
    return arr[1:1 + v], arr[1 + v:]


def layout(shared):
    v = int(np.frombuffer(shared, dtype="<u8", count=1)[0])
    vbytes = (v + 7) // 8
    cost = math.ceil(len(shared) / PARTITIONS)
    return v, vbytes, BUDGET_BYTES - cost - vbytes


def build(text: bytes, shared: bytes) -> bytes:
    v, vbytes, bloom = layout(shared)
    vocab, stop = parse(shared)
    vbits = np.zeros(vbytes * 8, dtype=bool)
    c5 = np.unique(codes_n(text, 5)) | np.uint64(TAG5)
    at = np.minimum(np.searchsorted(vocab, c5), v - 1)
    vbits[at[vocab[at] == c5]] = True
    codes = np.unique(codes_n(text, 4))
    at = np.minimum(np.searchsorted(vocab, codes), v - 1)
    inv = vocab[at] == codes
    vbits[at[inv]] = True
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
        vocab, stop = parse(shared)
        _CACHE[shared] = ({int(x): i for i, x in enumerate(vocab.tolist())}, frozenset(stop.tolist()), layout(shared))
    vmap, stop, (v, vbytes, bloom) = _CACHE[shared]
    size = bloom * 8
    for i in range(len(query) - 4 + 1):
        code = int.from_bytes(query[i:i + 4], "little")
        j = vmap.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
        elif code not in stop:
            p = (((code * C) % (1 << 64)) >> 32) % size
            if not (summary[vbytes + (p >> 3)] >> (p & 7)) & 1:
                return False
    for i in range(len(query) - 5 + 1):
        j = vmap.get(int.from_bytes(query[i:i + 5], "little") | TAG5)
        if j is not None and not (summary[j >> 3] >> (j & 7)) & 1:
            return False
    return True
