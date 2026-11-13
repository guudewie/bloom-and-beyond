# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
# Every partition pays ceil(len(shared) / PARTITIONS) bytes, for the arm's training partitions.
PARTITIONS = 9423
STEP = 10
N = 4
K = 1
THRESHOLD = 0.99
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)[:K]


def codes_of(data: bytes) -> np.ndarray:
    """Every n-gram of the data, as a little-endian integer."""
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


LOW = 0.30
ALLC = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)


def codes5(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - 4, 0)
    c = np.zeros(w, dtype=np.uint64)
    for j in range(5):
        c |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return c


def _split3(shared):
    if not shared:
        z = np.zeros(0, "<u8")
        return z, z, z
    ns = int.from_bytes(shared[:8], "little")
    nf = int.from_bytes(shared[8:16], "little")
    arr = np.frombuffer(shared, dtype="<u8", offset=16)
    return arr[:ns], arr[ns:ns + nf], arr[ns + nf:]


def _split(shared):
    s, f, _ = _split3(shared)
    return s, f


def train(partitions) -> bytes:
    sampled = []
    s5 = []
    for i, text in enumerate(partitions):
        if i % STEP == 0:
            sampled.append(np.unique(codes_of(text)))
        if i % 20 == 0:
            s5.append(np.unique(codes5(text)))
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    stop = grams[counts >= math.ceil(THRESHOLD * len(sampled))].astype("<u8")
    freq = grams[(counts >= math.ceil(LOW * len(sampled))) &
                 (counts < math.ceil(THRESHOLD * len(sampled)))].astype("<u8")
    g5, c5 = np.unique(np.concatenate(s5), return_counts=True)
    del s5
    f5 = g5[(c5 >= math.ceil(0.4 * len(sampled) / 2)) & (c5 < math.ceil(0.95 * len(sampled) / 2))]
    f5 = np.sort(f5).astype("<u8")
    return (len(stop).to_bytes(8, "little") + len(freq).to_bytes(8, "little")
            + stop.tobytes() + freq.tobytes() + f5.tobytes())


def build(text: bytes, shared: bytes) -> bytes:
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    codes = np.unique(codes_of(text))
    stop, freq, f5 = _split3(shared)
    nb5 = (len(f5) + 7) // 8 * 8
    b5 = np.zeros(nb5, dtype=bool)
    if len(f5):
        c5 = np.unique(codes5(text))
        if len(c5):
            at = np.minimum(np.searchsorted(f5, c5), len(f5) - 1)
            hit = f5[at] == c5
            b5[at[hit]] = True
    total -= nb5
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    nb = (len(freq) + 7) // 8 * 8
    fbits = np.zeros(nb, dtype=bool)
    if len(freq):
        at = np.minimum(np.searchsorted(freq, codes), len(freq) - 1)
        hit = freq[at] == codes
        fbits[at[hit]] = True
        codes = codes[~hit]
    size = total - nb - 8
    n = max(len(codes), 1)
    k = max(1, min(3, int(size / n * math.log(2))))
    bits = np.zeros(size, dtype=bool)
    for constant in ALLC[:k]:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(fbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes()
            + np.packbits(b5, bitorder="little").tobytes())


_STOP_SETS = {}  # shared summary -> its stop-list as a set, built once per process


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        s, f, f5 = _split3(shared)
        _STOP_SETS[shared] = (frozenset(s.tolist()),
                              {c: j for j, c in enumerate(f.tolist())},
                              (len(f) + 7) // 8,
                              {c: j for j, c in enumerate(f5.tolist())},
                              (len(f5) + 7) // 8)
    stop, fidx, nbytes, f5idx, nb5 = _STOP_SETS[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8 - nbytes * 8 - 8 - nb5 * 8
    consts = ALLC[:summary[0]]
    summary = summary[1:]
    if f5idx:
        off = nbytes + size // 8
        for i in range(len(query) - 4):
            j = f5idx.get(int.from_bytes(query[i:i + 5], "little"))
            if j is not None and not (summary[off + (j >> 3)] >> (j & 7)) & 1:
                return False
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        j = fidx.get(code)
        if j is not None:
            if not (summary[j >> 3] >> (j & 7)) & 1:
                return False
            continue
        for constant in consts:
            position = (((code * constant) % (1 << 64)) >> 32) % size
            if not (summary[nbytes + (position >> 3)] >> (position & 7)) & 1:
                return False
    return True
# EVOLVE-BLOCK-END