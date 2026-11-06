import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 4
N = 4
STOP_T = 0.99
V = 28000

C = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    buf = np.where((buf >= 65) & (buf <= 90), buf + 32, buf).astype(np.uint8)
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
    top = np.argsort(-c, kind="stable")[:V]
    vocab = np.sort(g[top])
    return (np.array([len(vocab)], "<u4").tobytes() + vocab.astype("<u4").tobytes()
            + stop.astype("<u4").tobytes())


def parse(shared):
    arr = np.frombuffer(shared, dtype="<u4")
    v = int(arr[0])
    return arr[1:1 + v].astype(np.uint64), arr[1 + v:].astype(np.uint64)


def layout(shared):
    v = int(np.frombuffer(shared, dtype="<u4", count=1)[0])
    vbytes = (v + 7) // 8
    cost = math.ceil(len(shared) / PARTITIONS)
    bloom = BUDGET_BYTES - cost - vbytes
    return v, vbytes, bloom


def build(text: bytes, shared: bytes) -> bytes:
    v, vbytes, bloom = layout(shared)
    vocab, stop = parse(shared)
    codes = np.unique(codes_of(text))
    vbits = np.zeros(vbytes * 8, dtype=bool)
    at = np.minimum(np.searchsorted(vocab, codes), v - 1)
    inv = vocab[at] == codes
    vbits[at[inv]] = True
    rest = codes[~inv]
    at = np.minimum(np.searchsorted(stop, rest), max(len(stop) - 1, 0))
    if len(stop):
        rest = rest[stop[at] != rest]
    size = bloom * 8
    bbits = np.zeros(size, dtype=bool)
    pos = ((rest * np.uint64(C)) >> np.uint64(32)) % np.uint64(size)
    bbits[pos.astype(np.int64)] = True
    return np.packbits(vbits, bitorder="little").tobytes() + np.packbits(bbits, bitorder="little").tobytes()


_CACHE = {}
_LOW = bytes((b + 32) if 65 <= b <= 90 else b for b in range(256))


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _CACHE:
        vocab, stop = parse(shared)
        _CACHE[shared] = ({int(x): i for i, x in enumerate(vocab.tolist())}, frozenset(stop.tolist()), layout(shared))
    vmap, stop, (v, vbytes, bloom) = _CACHE[shared]
    size = bloom * 8
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N].translate(_LOW), "little")
        j = vmap.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
        elif code not in stop:
            p = (((code * C) % (1 << 64)) >> 32) % size
            if not (summary[vbytes + (p >> 3)] >> (p & 7)) & 1:
                return False
    return True
