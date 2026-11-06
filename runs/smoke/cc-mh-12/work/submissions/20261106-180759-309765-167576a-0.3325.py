import math
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
K = 100000
MAXDF = 0.5


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(t)) for i, t in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    keep = counts <= MAXDF * len(sampled)
    grams, counts = grams[keep], counts[keep]
    top = np.argsort(-counts, kind="stable")[:K]
    return np.sort(grams[top]).astype("<u8").tobytes()


def _size(shared):
    return (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8


def build(text: bytes, shared: bytes) -> bytes:
    size = _size(shared)
    dic = np.frombuffer(shared, dtype="<u8")
    codes = np.unique(codes_of(text))
    at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
    idx = at[dic[at] == codes]
    bits = np.zeros(size, dtype=bool)
    bits[idx % size] = True
    return np.packbits(bits, bitorder="little").tobytes()


_D = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    if shared not in _D:
        a = np.frombuffer(shared, dtype="<u8").tolist()
        _D[shared] = {g: i for i, g in enumerate(a)}
    d = _D[shared]
    size = _size(shared)
    for i in range(len(query) - N + 1):
        j = d.get(int.from_bytes(query[i:i + N], "little"))
        if j is not None:
            p = j % size
            if not (summary[p >> 3] >> (p & 7)) & 1:
                return False
    return True
