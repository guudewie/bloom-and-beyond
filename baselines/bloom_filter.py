"""An n-gram Bloom filter (Bloom 1970): one partition's summary records its N-byte n-grams.

    build(text) -> bytes         set K bits for every n-gram of the partition
    may_contain(summary, query)  False only if a bit of one of the query's n-grams is unset

A query shorter than N has no n-grams to check, so its partition is scanned. Each hash
function multiplies an n-gram by a constant and keeps the high bits. The filter takes the
whole metadata budget.
"""
import numpy as np

BUDGET_BYTES = 6_250
BITS = BUDGET_BYTES * 8
N = 4
K = 1
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x27D4EB2F165667C5)[:K]


def build(text: bytes) -> bytes:
    buf = np.frombuffer(text, dtype=np.uint8)
    windows = len(buf) - N + 1
    bits = np.zeros(BITS, dtype=bool)
    if windows > 0:
        codes = np.zeros(windows, dtype=np.uint64)
        for j in range(N):
            codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
        for constant in CONSTANTS:
            positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(BITS)
            bits[positions.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


def may_contain(summary: bytes, query: bytes) -> bool:
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        for constant in CONSTANTS:
            position = (((code * constant) % (1 << 64)) >> 32) % BITS
            if not (summary[position >> 3] >> (position & 7)) & 1:
                return False
    return True
