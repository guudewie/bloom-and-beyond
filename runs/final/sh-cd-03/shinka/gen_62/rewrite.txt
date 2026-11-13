# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 9423
STEP = 5
N = 4
THRESHOLD = 0.9995
C1 = 0x9E3779B97F4A7C15
C2 = 0xC2B2AE3D27D4EB4F
M64 = (1 << 64) - 1
DICT_LOW = 0.22
DICT_MAX = 24000


def codes_of(data: bytes) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    windows = max(len(buf) - N + 1, 0)
    codes = np.zeros(windows, dtype=np.uint64)
    for j in range(N):
        codes |= buf[j:j + windows].astype(np.uint64) << np.uint64(8 * j)
    return codes


def train(partitions) -> bytes:
    acc_g = np.zeros(0, np.uint32)
    acc_c = np.zeros(0, np.int64)
    batch = []
    nsamp = 0

    def merge(acc_g, acc_c, batch):
        g, c = np.unique(np.concatenate(batch), return_counts=True)
        allg = np.concatenate([acc_g, g])
        allc = np.concatenate([acc_c, c.astype(np.int64)])
        ng, inv = np.unique(allg, return_inverse=True)
        return ng, np.bincount(inv, weights=allc).astype(np.int64)

    for i, text in enumerate(partitions):
        if i % STEP == 0:
            batch.append(np.unique(codes_of(text).astype(np.uint32)))
            nsamp += 1
            if len(batch) >= 200:
                acc_g, acc_c = merge(acc_g, acc_c, batch)
                batch = []
    if batch:
        acc_g, acc_c = merge(acc_g, acc_c, batch)
    if nsamp == 0:
        return b""
    grams, counts = acc_g, acc_c
    hi = math.ceil(THRESHOLD * nsamp)
    stop = np.sort(grams[counts >= hi])
    mask = (counts < hi) & (counts >= math.ceil(DICT_LOW * nsamp))
    dg, dc = grams[mask], counts[mask]
    order = np.argsort(-dc, kind="stable")[:DICT_MAX]
    dic = np.sort(dg[order])
    head = np.array([len(stop), len(dic)], dtype="<u4")
    return head.tobytes() + stop.astype("<u4").tobytes() + dic.astype("<u4").tobytes()


def _parse(shared):
    if len(shared) < 8:
        return np.zeros(0, np.uint32), np.zeros(0, np.uint32)
    ns, nd = np.frombuffer(shared[:8], dtype="<u4")
    ns, nd = int(ns), int(nd)
    stop = np.frombuffer(shared[8:8 + 4 * ns], dtype="<u4")
    dic = np.frombuffer(shared[8 + 4 * ns:8 + 4 * ns + 4 * nd], dtype="<u4")
    return stop, dic


def _total(shared):
    return BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)


def _isin(arr, codes):
    if len(arr) == 0 or len(codes) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), np.int64)
    at = np.minimum(np.searchsorted(arr, codes), len(arr) - 1)
    return arr[at] == codes, at


def _hpos(keys, c, size):
    return (((keys * np.uint64(c)) >> np.uint64(32)) % np.uint64(size)).astype(np.int64)


def build(text: bytes, shared: bytes = b"") -> bytes:
    stop, dic = _parse(shared)
    total = _total(shared)
    mb = (len(dic) + 7) // 8
    avail = total - mb - 2
    allc = codes_of(text).astype(np.uint32)
    codes = np.unique(allc)
    sm, _ = _isin(stop, codes)
    codes = codes[~sm]
    dbits = np.zeros(mb * 8, dtype=bool)
    dm, at = _isin(dic, codes)
    dbits[at[dm]] = True
    rare = codes[~dm].astype(np.uint64)
    # pair keys: 8-grams where both halves are dictionary grams
    pairs = np.zeros(0, np.uint64)
    if len(dic) and len(allc) > 4:
        isd, _ = _isin(dic, allc)
        ok = isd[:-4] & isd[4:]
        a = allc[:-4][ok].astype(np.uint64)
        b = allc[4:][ok].astype(np.uint64)
        pairs = np.unique(a | (b << np.uint64(32)))
    nr, npr = len(rare), len(pairs)
    pbytes = 0
    if npr and avail > 0:
        pbytes = int(avail * npr / (npr + nr + 1))
        pbytes = min(pbytes, avail - max(1, avail // 4))
        pbytes = max(pbytes, 0)
    rbytes = avail - pbytes
    rbits = np.zeros(rbytes * 8, dtype=bool)
    if nr and rbytes:
        rbits[_hpos(rare, C1, rbytes * 8)] = True
    pb = np.zeros(pbytes * 8, dtype=bool)
    if npr and pbytes:
        pb[_hpos(pairs, C2, pbytes * 8)] = True
    return (pbytes.to_bytes(2, "little")
            + np.packbits(dbits, bitorder="little").tobytes()
            + np.packbits(rbits, bitorder="little").tobytes()
            + np.packbits(pb, bitorder="little").tobytes())


_CACHE = {}


def may_contain(summary: bytes, query: bytes, shared: bytes = b"") -> bool:
    c = _CACHE.get(shared)
    if c is None:
        stop, dic = _parse(shared)
        total = _total(shared)
        mb = (len(dic) + 7) // 8
        c = (frozenset(stop.tolist()), {g: i for i, g in enumerate(dic.tolist())}, mb, total - mb - 2)
        _CACHE[shared] = c
    stop, dic, mb, avail = c
    pbytes = summary[0] | (summary[1] << 8)
    rbytes = avail - pbytes
    rsize = rbytes * 8
    roff = 2 + mb
    poff = roff + rbytes
    L = len(query) - N + 1
    grams = [int.from_bytes(query[i:i + N], "little") for i in range(max(L, 0))]
    indic = []
    for code in grams:
        idx = dic.get(code)
        indic.append(idx is not None)
        if code in stop:
            continue
        if idx is not None:
            if not (summary[2 + (idx >> 3)] >> (idx & 7)) & 1:
                return False
            continue
        if rsize:
            p = (((code * C1) & M64) >> 32) % rsize
            if not (summary[roff + (p >> 3)] >> (p & 7)) & 1:
                return False
    if pbytes:
        psize = pbytes * 8
        for i in range(len(grams) - 4):
            if indic[i] and indic[i + 4]:
                key = grams[i] | (grams[i + 4] << 32)
                p = (((key * C2) & M64) >> 32) % psize
                if not (summary[poff + (p >> 3)] >> (p & 7)) & 1:
                    return False
    return True
# EVOLVE-BLOCK-END