# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
N = 4
THRESHOLD = 0.97
LOW = 0.25
MAXDICT = 28000
CONST = 0x9E3779B97F4A7C15


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    sampled = [np.unique(codes_of(text)) for i, text in enumerate(partitions) if i % STEP == 0]
    grams, counts = np.unique(np.concatenate(sampled), return_counts=True)
    n = len(sampled)
    hi = math.ceil(THRESHOLD * n)
    stop = grams[counts >= hi]
    mid = (counts >= math.ceil(LOW * n)) & (counts < hi)
    mg, mc = grams[mid], counts[mid]
    if len(mg) > MAXDICT:
        order = np.argsort(-mc, kind="stable")[:MAXDICT]
        mg = mg[order]
    mg = np.sort(mg)
    return (np.array([len(stop)], dtype="<u4").tobytes()
            + stop.astype("<u8").tobytes() + mg.astype("<u8").tobytes())


def _parse(shared):
    if not shared:
        return np.zeros(0, np.uint64), np.zeros(0, np.uint64)
    ns = int(np.frombuffer(shared[:4], dtype="<u4")[0])
    arr = np.frombuffer(shared[4:], dtype="<u8")
    return arr[:ns], arr[ns:]


def _sizes(shared, nd):
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    dbytes = (nd + 7) // 8
    return dbytes, (total - dbytes) * 8


def build(text: bytes, shared: bytes = b"") -> bytes:
    stop, dic = _parse(shared)
    dbytes, size = _sizes(shared, len(dic))
    codes = np.unique(codes_of(text))
    if len(stop) and len(codes):
        at = np.minimum(np.searchsorted(stop, codes), len(stop) - 1)
        codes = codes[stop[at] != codes]
    dbits = np.zeros(dbytes * 8, dtype=bool)
    if len(dic) and len(codes):
        at = np.minimum(np.searchsorted(dic, codes), len(dic) - 1)
        hit = dic[at] == codes
        dbits[at[hit]] = True
        codes = codes[~hit]
    bits = np.zeros(size, dtype=bool)
    if len(codes):
        positions = ((codes * np.uint64(CONST)) >> np.uint64(32)) % np.uint64(size)
        bits[positions.astype(np.int64)] = True
    return (np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(bits, bitorder="little").tobytes())


_STATE = {"shared": None}
_QCACHE = {}


def _compile(query, stop, dic, dbytes, size):
    probes = []
    seen = set()
    for i in range(len(query) - N + 1):
        code = int.from_bytes(query[i:i + N], "little")
        if code in stop or code in seen:
            continue
        seen.add(code)
        idx = dic.get(code)
        if idx is not None:
            probes.append((idx >> 3, 1 << (idx & 7)))
        else:
            p = (((code * CONST) % (1 << 64)) >> 32) % size
            probes.insert(0, (dbytes + (p >> 3), 1 << (p & 7)))
    return tuple(probes)


def may_contain(summary: bytes, query: bytes, shared: bytes = b"") -> bool:
    if _STATE["shared"] is not shared and _STATE["shared"] != shared:
        stop, dic = _parse(shared)
        _STATE["shared"] = shared
        _STATE["stop"] = frozenset(stop.tolist())
        _STATE["dic"] = {c: i for i, c in enumerate(dic.tolist())}
        _STATE["sizes"] = _sizes(shared, len(dic))
        _QCACHE.clear()
    probes = _QCACHE.get(query)
    if probes is None:
        dbytes, size = _STATE["sizes"]
        probes = _compile(query, _STATE["stop"], _STATE["dic"], dbytes, size)
        _QCACHE[query] = probes
    for b, m in probes:
        if not summary[b] & m:
            return False
    return True
# EVOLVE-BLOCK-END