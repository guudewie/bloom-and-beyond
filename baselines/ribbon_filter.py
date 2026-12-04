"""The n-gram filter with a stop-list, with a ribbon filter in place of the Bloom filter.

    train(partitions) -> bytes           the stop-list, sorted, 8 bytes per n-gram
    build(text, shared) -> bytes         a ribbon filter over every n-gram off the list
    may_contain(summary, query, shared)  False only if an n-gram off the list fails the filter

The stop-list is the one of stoplist_filter.py. The filter is a homogeneous ribbon filter
(Dillinger et al., 2022). One part of it is a bit vector Z. An n-gram hashes to a start position
and a 64-bit row, and it passes if the row's bits of Z from that position have even parity.
build() solves for a Z that every n-gram of the partition passes, by Gaussian elimination on the
rows. An absent n-gram passes one part with probability about one half, as long as the partition
has fewer n-grams than the part has bits.

The filter has two parts, sized for each partition. The first holds every n-gram and gets
1 / LOAD bits per n-gram. The second takes the bits left and holds the n-grams whose hash is below
a cutoff, as many as fit. The summary starts with the first part's bytes and the cutoff, two bytes
each. An absent n-gram below the cutoff passes with probability about one quarter.
"""
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 6_926
STEP = 10
N = 4
THRESHOLD = 0.95
WIDTH = 64
LOAD = 0.95
HEADER_BYTES = 4
MIN_PART_BYTES = 16
FREE_BITS_SEED = 1


def codes_of(data: bytes) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    return grams[counts >= math.ceil(THRESHOLD * len(sampled))].astype("<u8").tobytes()


def filter_bytes(shared: bytes) -> int:
    """The bytes the two parts share."""
    return BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS) - HEADER_BYTES


def mix(value: int) -> int:
    """A 64-bit hash of a 64-bit value (the finaliser of MurmurHash3)."""
    value = (value ^ (value >> 33)) * 0xFF51AFD7ED558CCD % (1 << 64)
    value = (value ^ (value >> 33)) * 0xC4CEB9FE1A85EC53 % (1 << 64)
    return value ^ (value >> 33)


def hashes_of(code: int, part: int) -> tuple[int, int]:
    """An n-gram's 32-bit hash and its row in one part. The row's lowest bit is always set."""
    hashed = mix(code | part << 8 * N)
    return hashed >> 32, mix(hashed) | 1


def start_of(hashed: int, size: int) -> int:
    """Where a row starts in a part of this many bits."""
    return (hashed * (size - WIDTH + 1)) >> 32


def solve(codes: list, part: int, size: int) -> bytes:
    """A Z of this many bits that every code passes."""
    pivots = [0] * size  # pivots[i] is a row whose lowest bit stands for Z[i], or 0 if none yet
    for code in codes:
        hashed, row = hashes_of(code, part)
        position = start_of(hashed, size)
        while row:
            held = pivots[position]
            if not held:
                pivots[position] = row
                break
            row ^= held
            if row:
                shift = (row & -row).bit_length() - 1
                row >>= shift
                position += shift

    free = np.random.default_rng(FREE_BITS_SEED + part).integers(0, 2, size).tolist()
    bits = [0] * size
    above = 0  # Z[i + 1] to Z[i + WIDTH - 1], lowest bit first
    for i in range(size - 1, -1, -1):
        row = pivots[i]
        bit = ((row >> 1) & above).bit_count() & 1 if row else free[i]
        bits[i] = bit
        above = ((above << 1) | bit) & ((1 << (WIDTH - 1)) - 1)
    return np.packbits(np.array(bits, dtype=bool), bitorder="little").tobytes()


def build(text: bytes, shared: bytes) -> bytes:
    codes = np.unique(codes_of(text))
    stop = np.frombuffer(shared, dtype="<u8")
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    codes = codes.tolist()
    total = filter_bytes(shared)
    first = min(total, max(math.ceil(len(codes) / LOAD / 8), MIN_PART_BYTES))
    second = total - first
    cutoff = 0
    if second >= MIN_PART_BYTES:
        cutoff = min(int(LOAD * second * 8 / max(len(codes), 1) * 65536), 65535)
    else:
        first, second = total, 0
    chosen = [code for code in codes if hashes_of(code, 2)[0] >> 16 < cutoff]
    header = first.to_bytes(2, "little") + cutoff.to_bytes(2, "little")
    return header + solve(codes, 0, first * 8) + (solve(chosen, 1, second * 8) if cutoff else b"")


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process
_QUERIES = {}    # (shared summary, query) -> per n-gram off the list, its hashes for the cutoff and both parts


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    key = (shared, query)
    if key not in _QUERIES:
        if shared not in _STOP_SETS:
            _STOP_SETS[shared] = frozenset(np.frombuffer(shared, dtype="<u8").tolist())
        codes = {int.from_bytes(query[i:i + N], "little") for i in range(len(query) - N + 1)}
        _QUERIES[key] = [(hashes_of(code, 2)[0] >> 16, *hashes_of(code, 0), *hashes_of(code, 1))
                         for code in sorted(codes - _STOP_SETS[shared])]
    first = summary[0] | summary[1] << 8
    cutoff = summary[2] | summary[3] << 8
    second = len(summary) - HEADER_BYTES - first
    for selector, hashed, row, second_hashed, second_row in _QUERIES[key]:
        start = HEADER_BYTES * 8 + start_of(hashed, first * 8)
        window = int.from_bytes(summary[start >> 3:(start >> 3) + 9], "little") >> (start & 7)
        if (window & row).bit_count() & 1:
            return False
        if selector < cutoff:
            start = (HEADER_BYTES + first) * 8 + start_of(second_hashed, second * 8)
            window = int.from_bytes(summary[start >> 3:(start >> 3) + 9], "little") >> (start & 7)
            if (window & second_row).bit_count() & 1:
                return False
    return True
