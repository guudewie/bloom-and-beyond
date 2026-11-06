import math
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
# (W, n): for every W-byte window of text, store the rarest n-gram in it.
CONFIG = [(6, 4), (10, 6), (16, 8)]
K = 2
STEP = 20
M64 = (1 << 64) - 1


def _pack(buf, off, n, w):
    c = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        c |= buf[off + j:off + j + w].astype(np.uint64) << np.uint64(8 * j)
    return c


def _ghash(buf, n, salt):
    w = len(buf) - n + 1
    h = np.full(w, salt, dtype=np.uint64)
    for off in range(0, n, 8):
        h ^= _pack(buf, off, min(8, n - off), w)
        h *= np.uint64(0x9E3779B97F4A7C15)
        h ^= h >> np.uint64(31)
    h *= np.uint64(0xC2B2AE3D27D4EB4F)
    h ^= h >> np.uint64(29)
    return h


def train(partitions) -> bytes:
    counts = np.zeros(65536, dtype=np.float64)
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        b = np.frombuffer(text, dtype=np.uint8).astype(np.int64)
        counts += np.bincount(b[:-1] * 256 + b[1:], minlength=65536)
    counts = counts.reshape(256, 256) + 0.01
    cond = -np.log2(counts / counts.sum(1, keepdims=True))
    uni = counts.sum(1)
    first = -np.log2(uni / uni.sum())
    table = np.clip(np.round(cond * 8), 0, 255).astype(np.uint8)
    return table.tobytes() + np.clip(np.round(first * 8), 0, 255).astype(np.uint8).tobytes()


def _scores(buf, n, shared):
    table = np.frombuffer(shared, dtype=np.uint8, count=65536).astype(np.uint32)
    first = np.frombuffer(shared, dtype=np.uint8, offset=65536).astype(np.uint32)
    b = buf.astype(np.int64)
    trans = table[b[:-1] * 256 + b[1:]]
    cs = np.concatenate([[0], np.cumsum(trans, dtype=np.uint64)])
    w = len(buf) - n + 1
    s = cs[n - 1:n - 1 + w] - cs[:w] + first[b[:w]]
    return s.astype(np.uint64)


def _keys(buf, W, n, shared):
    """Key of every W-byte window: composite (rarity << 40 | hash) of its rarest n-gram."""
    if len(buf) < W:
        return np.zeros(0, dtype=np.uint64)
    s = _scores(buf, n, shared)
    h = _ghash(buf, n, np.uint64(W * 1000 + n))
    comp = (np.minimum(s, np.uint64(0xFFFFFF)) << np.uint64(40)) | (h >> np.uint64(24))
    m = W - n + 1
    win = np.lib.stride_tricks.sliding_window_view(comp, m)
    return win.max(axis=1)


def _positions(keys, size):
    out = []
    for c in (0x9E3779B97F4A7C15, 0xD6E8FEB86659FD93)[:K]:
        x = keys * np.uint64(c)
        x ^= x >> np.uint64(32)
        out.append((x % np.uint64(size)).astype(np.int64))
    return np.concatenate(out)


def _size(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8


def build(text: bytes, shared: bytes) -> bytes:
    size = _size(shared)
    buf = np.frombuffer(text, dtype=np.uint8)
    keys = np.unique(np.concatenate([_keys(buf, W, n, shared) for W, n in CONFIG]))
    bits = np.zeros(size, dtype=bool)
    bits[_positions(keys, size)] = True
    return np.packbits(bits, bitorder="little").tobytes()


_CACHE = {}


def _query_positions(query, shared):
    size = _size(shared)
    buf = np.frombuffer(query, dtype=np.uint8)
    ks = [_keys(buf, W, n, shared) for W, n in CONFIG if len(buf) >= W]
    if not ks:
        return ()
    keys = np.unique(np.concatenate(ks))
    pos = _positions(keys, size).reshape(K, -1).T
    return tuple(tuple((int(p) >> 3, 1 << (int(p) & 7)) for p in row) for row in pos)


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    key = (query, len(shared), hash(shared))
    groups = _CACHE.get(key)
    if groups is None:
        groups = _CACHE[key] = _query_positions(query, shared)
    for group in groups:
        for byte, mask in group:
            if not summary[byte] & mask:
                return False
    return True
