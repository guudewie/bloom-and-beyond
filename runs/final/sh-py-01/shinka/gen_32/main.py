# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
N = 4
THRESHOLD = 0.99
LOW = 0.32
SAMP = 4
M64 = (1 << 64) - 1
SEL = 0xA24BAED4963EE407
CONSTANTS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
             0xD6E8FEB86659FD93, 0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53)


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _split(shared):
    if not shared:
        return np.zeros(0, "<u8"), np.zeros(0, "<u8")
    ns = int.from_bytes(shared[:8], "little")
    arr = np.frombuffer(shared, dtype="<u8", offset=8)
    return arr[:ns], arr[ns:]


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    stop = grams[counts >= math.ceil(THRESHOLD * len(sampled))].astype("<u8")
    freq = grams[(counts >= math.ceil(LOW * len(sampled))) &
                 (counts < math.ceil(THRESHOLD * len(sampled)))].astype("<u8")
    return len(stop).to_bytes(8, "little") + stop.tobytes() + freq.tobytes()


def _member(sorted_arr, codes):
    if not len(sorted_arr) or not len(codes):
        return np.zeros(len(codes), dtype=bool)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes


def build(text: bytes, shared: bytes) -> bytes:
    total = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
    allc = codes_of(text)
    stop, freq = _split(shared)
    common = np.union1d(stop, freq)
    # 8-grams with both halves common, content-sampled
    extra = np.zeros(0, dtype=np.uint64)
    if len(allc) > 4 and len(common):
        isc = _member(common, allc)
        both = isc[:-4] & isc[4:]
        lo = allc[:-4][both]
        hi = allc[4:][both]
        g8 = np.unique(lo | (hi << np.uint64(32)))
        h = (g8 * np.uint64(SEL)) >> np.uint64(60)
        g8 = g8[(h % np.uint64(SAMP)) == 0]
        # map to distinct domain: mix to avoid colliding with 4-gram codes
        extra = g8 * np.uint64(0x9FB21C651E98DF25) + np.uint64(0x1234567)
    codes = np.unique(allc)
    codes = codes[~_member(stop, codes)]
    nb = (len(freq) + 7) // 8 * 8
    fbits = np.zeros(nb, dtype=bool)
    if len(freq) and len(codes):
        at = np.minimum(np.searchsorted(freq, codes), len(freq) - 1)
        hit = freq[at] == codes
        fbits[at[hit]] = True
        codes = codes[~hit]
    codes = np.concatenate([codes, extra])
    size = total - nb - 8
    n = max(len(codes), 1)
    k = int(round(size / n * math.log(2)))
    k = max(1, min(len(CONSTANTS), k))
    bits = np.zeros(size, dtype=bool)
    for constant in CONSTANTS[:k]:
        positions = ((codes * np.uint64(constant)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (bytes([k]) + np.packbits(fbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_STOP_SETS = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _STOP_SETS:
        s, f = _split(shared)
        sl = s.tolist()
        fl = f.tolist()
        _STOP_SETS[shared] = (frozenset(sl),
                              {c: j for j, c in enumerate(fl)},
                              (len(f) + 7) // 8,
                              frozenset(sl) | frozenset(fl))
    stop, fidx, nbytes, common = _STOP_SETS[shared]
    size = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8 - nbytes * 8 - 8
    k = summary[0]
    base = 1 + nbytes
    consts = CONSTANTS[:k]
    L = len(query) - N + 1
    qc = [int.from_bytes(query[i:i + N], "little") for i in range(max(L, 0))]
    for code in qc:
        if code in stop:
            continue
        j = fidx.get(code)
        if j is not None:
            if not (summary[1 + (j >> 3)] >> (j & 7)) & 1:
                return False
            continue
        for constant in consts:
            position = (((code * constant) & M64) >> 32) % size
            if not (summary[base + (position >> 3)] >> (position & 7)) & 1:
                return False
    for i in range(len(qc) - 4):
        a = qc[i]
        b = qc[i + 4]
        if a in common and b in common:
            g = a | (b << 32)
            if (((g * SEL) & M64) >> 60) % SAMP:
                continue
            code = (g * 0x9FB21C651E98DF25 + 0x1234567) & M64
            for constant in consts:
                position = (((code * constant) & M64) >> 32) % size
                if not (summary[base + (position >> 3)] >> (position & 7)) & 1:
                    return False
    return True
# EVOLVE-BLOCK-END