# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 6926
STEP = 10
N = 4
K = 1
THRESHOLD = 0.9
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


MAXLIST = 60000
M = 24000


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    keep = counts >= 2
    grams, counts = grams[keep], counts[keep]
    order = np.argsort(-counts, kind="stable")[:MAXLIST]
    return grams[order].astype("<u4").tobytes()


def build(text: bytes, shared: bytes) -> bytes:
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - 4) * 8
    lst = np.frombuffer(shared, dtype="<u4").astype(np.uint64)
    L = len(lst)
    m = min(M, L)
    size = total - m
    codes = np.unique(codes_of(text))
    bits = np.zeros(total, dtype=bool)
    cut = 0
    if L and len(codes):
        srt = np.argsort(lst, kind="stable")
        sl = lst[srt]
        at = np.minimum(np.searchsorted(sl, codes), L - 1)
        hit = sl[at] == codes
        ranks = np.where(hit, srt[at], L).astype(np.int64)
        bits[ranks[ranks < m]] = True
        sel = ranks >= m
        codes = codes[sel]
        ranks = ranks[sel]
        if len(codes) > size:
            rs = np.sort(ranks)
            cut = min(int(rs[len(rs) - size]), L)
            codes = codes[ranks >= cut]
    for constant in CONSTANTS:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[m + positions.astype(np.int64)] = True
    return cut.to_bytes(4, "little") + np.packbits(bits, bitorder="little").tobytes()


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        _STOP_SETS[shared] = {g: r for r, g in enumerate(np.frombuffer(shared, dtype="<u4").tolist())}
    rank = _STOP_SETS[shared]
    L = len(rank)
    m = min(M, L)
    cut = int.from_bytes(summary[:4], "little")
    summary = summary[4:]
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - 4) * 8
    size = total - m
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        r = rank.get(code, L)
        if r < m:
            if not (summary[r >> 3] >> (r & 7)) & 1:
                return False
            continue
        if r < cut:
            continue
        for constant in CONSTANTS:
            position = m + (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[position >> 3] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END