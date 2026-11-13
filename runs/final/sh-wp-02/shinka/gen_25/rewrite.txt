# EVOLVE-BLOCK-START
import math

import numpy as np

BUDGET_BYTES = 6_250
PARTITIONS = 6926
STEP = 10
LENS = (3, 4, 5, 6, 8)
D = 20000
STOP_T = 0.97
LO_T = 0.03
HC = 0x9E3779B97F4A7C15
SC = 0xD6E8FEB86659FD93


def codes_of(data: bytes, n: int) -> np.ndarray:
    buf = np.frombuffer(data, dtype=np.uint8)
    w = max(len(buf) - n + 1, 0)
    codes = np.zeros(w, dtype=np.uint64)
    for j in range(n):
        codes |= buf[j:j + w].astype(np.uint64) << np.uint64(8 * j)
    return codes


def _sample(c, n):
    if n == 3:
        return c
    keep = 1 if n == 4 else 7
    h = (c * np.uint64(SC)) >> np.uint64(61)
    return c[h <= np.uint64(keep - 1)] if n != 4 else c[h < np.uint64(4)]


def train(partitions) -> bytes:
    acc_k = np.zeros(0, dtype=np.uint64)
    acc_c = np.zeros(0, dtype=np.int64)
    buf = []
    n = 0

    def merge(acc_k, acc_c, buf, prune):
        allk = np.concatenate([acc_k] + buf)
        w = np.concatenate([acc_c] + [np.ones(len(b), dtype=np.int64) for b in buf])
        u, inv = np.unique(allk, return_inverse=True)
        c = np.bincount(inv, weights=w).astype(np.int64)
        if prune:
            m = c >= 2
            u, c = u[m], c[m]
        return u, c

    with np.errstate(over="ignore"):
        for i, text in enumerate(partitions):
            if i % STEP:
                continue
            parts = []
            for L in LENS:
                c = np.unique(codes_of(text, L))
                if L >= 5:
                    h = (c * np.uint64(SC)) >> np.uint64(61)
                    c = c[h == np.uint64(0)]
                elif L == 4:
                    h = (c * np.uint64(SC)) >> np.uint64(63)
                    c = c[h == np.uint64(0)]
                parts.append(c)
            buf.append(np.unique(np.concatenate(parts)))
            n += 1
            if len(buf) >= 20:
                acc_k, acc_c = merge(acc_k, acc_c, buf, n > 60)
                buf = []
        if buf:
            acc_k, acc_c = merge(acc_k, acc_c, buf, False)
    if n == 0:
        return b""
    p = acc_c / n
    stop = np.sort(acc_k[p >= STOP_T])
    m = (p >= LO_T) & (p < STOP_T)
    ck, cp = acc_k[m], p[m]
    order = np.argsort(-(cp * (1 - cp)), kind="stable")[:D]
    dic = np.sort(ck[order])
    return (np.array([len(stop)], dtype="<u8").tobytes() + stop.astype("<u8").tobytes()
            + dic.astype("<u8").tobytes())


def split_shared(shared):
    if not shared:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint64)
    arr = np.frombuffer(shared, dtype="<u8").astype(np.uint64)
    ns = int(arr[0])
    return arr[1:1 + ns], arr[1 + ns:]


def _member(sorted_arr, codes):
    if len(sorted_arr) == 0 or len(codes) == 0:
        return np.zeros(len(codes), dtype=bool), np.zeros(len(codes), dtype=np.int64)
    at = np.minimum(np.searchsorted(sorted_arr, codes), len(sorted_arr) - 1)
    return sorted_arr[at] == codes, at


def build(text: bytes, shared: bytes) -> bytes:
    total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
    stop, dic = split_shared(shared)
    nd = len(dic)
    tbits = total * 8
    bsize = tbits - nd
    bits = np.zeros(tbits, dtype=bool)
    with np.errstate(over="ignore"):
        for L in LENS:
            c = np.unique(codes_of(text, L))
            hit, at = _member(dic, c)
            bits[at[hit]] = True
            if L == 4:
                rest = c[~hit]
                sh, _ = _member(stop, rest)
                rest = rest[~sh]
                if len(rest) and bsize > 0:
                    pos = ((rest * np.uint64(HC)) >> np.uint64(32)) % np.uint64(bsize)
                    bits[nd + pos.astype(np.int64)] = True
    return np.packbits(bits, bitorder="little").tobytes()


_SH = {}
_Q = {}


def may_contain(summary: bytes, query: bytes, shared: bytes) -> bool:
    st = _SH.get(shared)
    if st is None:
        s, d = split_shared(shared)
        st = (frozenset(s.tolist()), {c: i for i, c in enumerate(d.tolist())}, len(d))
        _SH.clear()
        _Q.clear()
        _SH[shared] = st
    pl = _Q.get(query)
    if pl is None:
        stop, dmap, nd = st
        total = BUDGET_BYTES - math.ceil(len(shared) / PARTITIONS)
        bsize = total * 8 - nd
        ps = []
        seen = set()
        for L in reversed(LENS):
            for i in range(len(query) - L + 1):
                code = int.from_bytes(query[i:i + L], "little")
                if code in stop:
                    continue
                idx = dmap.get(code)
                if idx is None:
                    if L == 4 and bsize > 0:
                        idx = nd + ((((code * HC) % (1 << 64)) >> 32) % bsize)
                    else:
                        continue
                if idx not in seen:
                    seen.add(idx)
                    ps.append(idx)
        pl = ps
        _Q[query] = pl
    for p in pl:
        if not (summary[p >> 3] >> (p & 7)) & 1:
            return False
    return True
# EVOLVE-BLOCK-END