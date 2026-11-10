import math
import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 10
NS = (4, 6, 8)          # gram lengths used as features
BLOOM_NS = (4,)         # lengths whose non-dict, non-stop grams go into the bloom
STOP = {4: 0.99, 6: 0.99, 8: 0.99}
DLO = {4: 0.3, 6: 0.3, 8: 0.3}   # dict grams: DLO <= df < STOP
M64 = (1 << 64) - 1
C1, C2, C3 = 0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9


def keys_of(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    a = np.zeros(w, dtype=np.uint64)
    for j in range(min(n, 8)):
        a |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    k = a * np.uint64(C1)
    if n > 8:
        b = np.zeros(w, dtype=np.uint64)
        for j in range(8, n):
            b |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * (j - 8))
        k ^= b * np.uint64(C2)
    k ^= np.uint64((n * C3) & M64)
    k ^= k >> np.uint64(29)
    k *= np.uint64(C2)
    k ^= k >> np.uint64(32)
    return k


def train(partitions) -> bytes:
    acc = {n: [] for n in NS}
    cnt = 0
    for i, text in enumerate(partitions):
        if i % STEP:
            continue
        cnt += 1
        for n in NS:
            acc[n].append(np.unique(keys_of(text, n)))
    stop, dic = [], []
    for n in NS:
        g, c = np.unique(np.concatenate(acc[n]), return_counts=True)
        acc[n] = None
        df = c / cnt
        stop.append(g[df >= STOP[n]])
        dic.append(g[(df >= DLO[n]) & (df < STOP[n])])
    stop = np.sort(np.concatenate(stop))
    dic = np.sort(np.concatenate(dic))
    return np.array([len(stop)], dtype="<u8").tobytes() + stop.astype("<u8").tobytes() + dic.astype("<u8").tobytes()


_SH = {}


def parse(shared):
    r = _SH.get(shared)
    if r is None:
        arr = np.frombuffer(shared, dtype="<u8")
        ns = int(arr[0])
        stop = arr[1:1 + ns]
        dic = arr[1 + ns:]
        m = (BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)) * 8
        r = (stop, dic, m, frozenset(stop.tolist()), {int(k): i for i, k in enumerate(dic.tolist())})
        _SH[shared] = r
    return r


def member(sorted_arr, keys):
    if len(sorted_arr) == 0:
        return np.zeros(len(keys), dtype=bool)
    at = np.minimum(np.searchsorted(sorted_arr, keys), len(sorted_arr) - 1)
    return sorted_arr[at] == keys, at


def build(text: bytes, shared: bytes) -> bytes:
    stop, dic, m, _, _ = parse(shared)
    D = len(dic)
    bits = np.zeros(m, dtype=bool)
    for n in NS:
        k = np.unique(keys_of(text, n))
        if len(stop):
            k = k[~member(stop, k)[0]]
        if D:
            isd, at = member(dic, k)
            bits[at[isd]] = True
            k = k[~isd]
        if n in BLOOM_NS:
            bits[(D + (k % np.uint64(m - D))).astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


_Q = {}


def plan(query, shared):
    stop, dic, m, sset, dmap = parse(shared)
    D = len(dic)
    checks = set()
    for n in NS:
        if len(query) < n:
            continue
        for k in keys_of(query, n).tolist():
            if k in sset:
                continue
            i = dmap.get(k)
            if i is None:
                if n not in BLOOM_NS:
                    continue
                i = D + k % (m - D)
            checks.add((i >> 3, 1 << (i & 7)))
    return tuple(checks)


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    key = (query, shared)
    c = _Q.get(key)
    if c is None:
        c = _Q[key] = plan(query, shared)
    for i, mk in c:
        if not summary[i] & mk:
            return False
    return True
