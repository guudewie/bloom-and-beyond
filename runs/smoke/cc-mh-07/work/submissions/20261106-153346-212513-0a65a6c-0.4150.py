import math
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 3
N = 4
T0 = 0.97
T1 = 0.6
OVER = 40
MUL = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)) for i, t in enumerate(partitions) if i % STEP == 0]
    n = len(sampled)
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    stop = grams[counts >= math.ceil(T0 * n)]
    dic = grams[(counts >= math.ceil(T1 * n)) & (counts < math.ceil(T0 * n))]
    return (np.uint32(len(stop)).tobytes() + stop.astype("<u4").tobytes()
            + dic.astype("<u4").tobytes())


_CACHE = {}


def _load(shared):
    if shared not in _CACHE:
        k = int(np.frombuffer(shared[:4], dtype="<u4")[0])
        a = np.frombuffer(shared[4:], dtype="<u4").astype(np.uint64)
        _CACHE[shared] = (a[:k], a[k:], frozenset(a[:k].tolist()),
                          {v: i for i, v in enumerate(a[k:].tolist())})
    return _CACHE[shared]


def _size(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8


def build(text: bytes, shared: bytes) -> bytes:
    size = _size(shared) // 2
    mid = len(text) // 2
    return (_seg(text[:mid + OVER], shared, size) + _seg(text[mid:], shared, size))


def _seg(text, shared, size):
    stop, dic, _, _ = _load(shared)
    codes = np.unique(codes_of(text))
    bits = np.zeros(size, dtype=bool)
    if len(stop):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    E = len(dic)
    if E:
        at = np.minimum(np.searchsorted(dic, codes), E - 1)
        isd = dic[at] == codes
        bits[at[isd]] = True
        codes = codes[~isd]
    pos = ((codes * np.uint64(MUL)) >> np.uint64(32)) % np.uint64(size - E) + np.uint64(E)
    bits[pos.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    h = len(summary) // 2
    if len(query) > OVER:
        return _chk(summary[:h], query, shared) or _chk(summary[h:], query, shared) or _chk_split(summary, query, shared)
    return _chk(summary[:h], query, shared) or _chk(summary[h:], query, shared)


def _chk_split(summary, query, shared):
    # long query: sound fallback, each gram present in either half
    h = len(summary) // 2
    for i in range(len(query) - N + 1):
        q = query[i:i + N]
        if not (_chk(summary[:h], q, shared) or _chk(summary[h:], q, shared)):
            return False
    return True


def _chk(summary, query, shared):
    _, _, stop, dic = _load(shared)
    size = len(summary) * 8
    E = len(dic)
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop:
            continue
        if code in dic:
            position = dic[code]
        else:
            position = ((((code * MUL) % (1 << 64)) >> 32) % (size - E)) + E
        if not (summary[position >> 3] >> (position & 7)) & 1:
            return False
    return True
