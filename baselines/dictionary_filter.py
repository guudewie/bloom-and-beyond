"""The design the searches converged on, written directly: exact bits for frequent n-grams, a
Bloom filter for the rest.

    train(partitions) -> bytes           the stop-list, the n-gram dictionary and the long-gram dictionary
    build(text, shared) -> bytes         one bit per dictionary entry, then a Bloom filter over the other n-grams
    may_contain(summary, query, shared)  False only if a dictionary bit or a Bloom bit of the query is unset

An n-gram on the stop-list is in at least THRESHOLD of the sampled training partitions and is
neither stored nor checked, as in stoplist_filter.py. The DICT most frequent n-grams below the
stop-list get one exact bit per partition, so they never give a false positive and no longer fill
the Bloom filter. The LONG_DICT long grams of LONG_N bytes whose share of partitions is nearest
one half get an exact bit too: a query can hold only n-grams the partition has and still be absent,
and a long gram can show that. The Bloom filter takes the bytes left.

Not a search result. It is a second baseline that asks how much of the searches' gain this design
gives when it is written once and only its sizes are tuned (baselines/dictionary_search.py).
"""
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 6_926
STEP = 10
LONG_STEP = 40
N = 4
THRESHOLD = 0.95
DICT = 20_000
LONG_N = 8
LONG_DICT = 0
CONSTANT = 0x9E3779B97F4A7C15


def codes_of(data: bytes, n: int) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - n + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    short, long = [], []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            short.append(np.unique(codes_of(text, N)))
        if LONG_DICT and i % LONG_STEP == 0:
            long.append(np.unique(codes_of(text, LONG_N)))
    grams, counts = np.unique(np.concatenate(short), return_counts=True)
    listed = counts >= math.ceil(THRESHOLD * len(short))
    stop = grams[listed]
    rest, rest_counts = grams[~listed], counts[~listed]
    entries = np.sort(rest[np.argsort(-rest_counts, kind="stable")[:DICT]])
    long_entries = np.zeros(0, dtype=np.uint64)
    if LONG_DICT:
        grams, counts = np.unique(np.concatenate(long), return_counts=True)
        nearest_half = np.argsort(np.abs(counts / len(long) - 0.5), kind="stable")[:LONG_DICT]
        long_entries = np.sort(grams[nearest_half])
    header = np.array([len(stop), len(entries), len(long_entries)], dtype="<u8")
    return b"".join(part.astype("<u8").tobytes() for part in (header, stop, entries, long_entries))


def parts_of(shared: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The stop-list, the dictionary and the long-gram dictionary, each sorted."""
    values = np.frombuffer(shared, dtype="<u8")
    stops, entries = int(values[0]), int(values[1])
    return values[3:3 + stops], values[3 + stops:3 + stops + entries], values[3 + stops + entries:]


def present(sorted_values: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """For each code, whether it is among the sorted values."""
    if not len(sorted_values):
        return np.zeros(len(codes), dtype=bool)
    at = np.minimum(np.searchsorted(sorted_values, codes), len(sorted_values) - 1)
    return sorted_values[at] == codes


def build(text: bytes, shared: bytes) -> bytes:
    stop, entries, long_entries = parts_of(shared)
    exact = len(entries) + len(long_entries)
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8 - exact
    bits = np.zeros(exact + size, dtype=bool)
    codes = np.unique(codes_of(text, N))
    codes = codes[~present(stop, codes)]
    bits[:len(entries)] = present(codes, entries)
    if len(long_entries):
        bits[len(entries):exact] = present(np.unique(codes_of(text, LONG_N)), long_entries)
    codes = codes[~present(entries, codes)]
    positions = ((codes * np.uint64(CONSTANT)) >> np.uint64(32)) % np.uint64(size)
    bits[exact + positions.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


_SHARED = {}   # shared summary -> (stop-list as a set, n-gram -> bit, long gram -> bit, Bloom size, its offset)
_QUERIES = {}  # (shared summary, query) -> the bits that must all be set


def bits_to_check(query: bytes, shared: bytes) -> list[int]:
    if shared not in _SHARED:
        stop, entries, long_entries = parts_of(shared)
        exact = len(entries) + len(long_entries)
        _SHARED[shared] = (frozenset(stop.tolist()),
                           {code: i for i, code in enumerate(entries.tolist())},
                           {code: len(entries) + i for i, code in enumerate(long_entries.tolist())},
                           (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8 - exact, exact)
    stop, entry_bit, long_bit, size, offset = _SHARED[shared]
    positions = set()
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        if code in entry_bit:
            positions.add(entry_bit[code])
        else:
            positions.add(offset + (((code * CONSTANT) % (1 << 64)) >> 32) % size)
    for i in range(len(query) - LONG_N + 1 if long_bit else 0):
        code = int.from_bytes(query[i:i + LONG_N], "little")
        if code in long_bit:
            positions.add(long_bit[code])
    return sorted(positions)


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    key = (shared, query)
    if key not in _QUERIES:
        _QUERIES[key] = bits_to_check(query, shared)
    for position in _QUERIES[key]:
        if not (summary[position >> 3] >> (position & 7)) & 1:
            return False
    return True
