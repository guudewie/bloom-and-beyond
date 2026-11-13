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


import zlib

TOP = 65536
MIN_BLOOM = 1500


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    order = np.argsort(-counts, kind="stable")[:TOP]
    return grams[order].astype("<u4").tobytes()


def build(text: bytes, shared: bytes) -> bytes:
    limit = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    codes = np.unique(codes_of(text))
    ranked = np.frombuffer(shared, dtype="<u4").astype(np.uint64)
    present = np.zeros(len(ranked), dtype=bool)
    comp = b""
    if len(ranked) and len(codes):
        srt = np.argsort(ranked, kind="stable")
        sv = ranked[srt]
        at = np.minimum(np.searchsorted(sv, codes), len(sv) - 1)
        hit = sv[at] == codes
        present[srt[at[hit]]] = True
        comp = zlib.compress(np.packbits(~present, bitorder="little").tobytes(), 9)
        if limit - 2 - len(comp) >= MIN_BLOOM:
            codes = codes[~hit]
        else:
            comp = b""
    nbytes = limit - 2 - len(comp)
    size = nbytes * 8
    bits = np.zeros(size, dtype=bool)
    positions = ((codes * np.uint64(CONSTANTS[0])) >> np.uint64(32)) % np.uint64(size)
    bits[positions.astype(np.int64)] = True
    return len(comp).to_bytes(2, "little") + comp + np.packbits(bits, bitorder="little").tobytes()


_STOP_SETS = {}
_DEC = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        _STOP_SETS[shared] = {c: i for i, c in enumerate(np.frombuffer(shared, dtype="<u4").tolist())}
    stop = _STOP_SETS[shared]
    dec = _DEC.get(summary)
    if dec is None:
        clen = int.from_bytes(summary[:2], "little")
        miss = zlib.decompress(summary[2:2 + clen]) if clen else None
        bloom = summary[2 + clen:]
        dec = (miss, bloom, len(bloom) * 8)
        _DEC[summary] = dec
    miss, bloom, size = dec
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        idx = stop.get(code)
        if idx is not None:
            if miss is not None:
                if (miss[idx >> 3] >> (idx & 7)) & 1:
                    return False
                continue
        position = (((code * CONSTANTS[0]) % (1 << 64)) >> 32) % size
        if not (bloom[position >> 3] >> (position & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END