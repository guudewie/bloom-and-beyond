import numpy as np, time
W = 64
MASK = (1 << W) - 1
def keyhash(codes, salt):
    """codes uint64 array -> (start-hash32, coeff64, bit)"""
    h = (codes + np.uint64(salt)) * np.uint64(0x9E3779B97F4A7C15)
    h ^= h >> np.uint64(29)
    h2 = h * np.uint64(0xBF58476D1CE4E5B9)
    h2 ^= h2 >> np.uint64(32)
    h3 = h2 * np.uint64(0x94D049BB133111EB)
    h3 ^= h3 >> np.uint64(29)
    return (h >> np.uint64(32)), (h2 | np.uint64(1)), ((h3 >> np.uint64(40)) & np.uint64(1))
def build(codes, m, salt):
    hs, cs, bs = keyhash(codes, salt)
    starts = ((hs * np.uint64(m - W + 1)) >> np.uint64(32)).tolist()
    rows = [0] * m; rhs = [0] * m
    for s, c, b in zip(starts, cs.tolist(), bs.tolist()):
        while True:
            r = rows[s]
            if r == 0:
                rows[s] = c; rhs[s] = b; break
            c ^= r; b ^= rhs[s]
            if c == 0:
                if b: return None
                break
            tz = (c & -c).bit_length() - 1
            s += tz; c >>= tz
    sol = bytearray((m + 7) // 8 + 9)
    Wv = 0; wm = (1 << (W - 1)) - 1
    for i in range(m - 1, -1, -1):
        r = rows[i]
        if r:
            bit = rhs[i] ^ (((r >> 1) & Wv).bit_count() & 1)
        else:
            bit = 0
        if bit: sol[i >> 3] |= 1 << (i & 7)
        Wv = ((Wv << 1) | bit) & wm
    return bytes(sol)
def query(sol, m, hs, c, b):
    s = (hs * (m - W + 1)) >> 32
    win = int.from_bytes(sol[s >> 3:(s >> 3) + 9], 'little') >> (s & 7)
    return ((win & c).bit_count() & 1) == b
if __name__ == '__main__':
    rng = np.random.default_rng(1)
    for n in [5000, 20000, 30000]:
        codes = np.unique(rng.integers(0, 2**60, n, dtype=np.uint64))
        for ov in [1.02, 1.04, 1.06, 1.08]:
            m = int(n * ov) + W; fails = 0; t = time.time()
            for salt in range(10):
                sol = build(codes, m, salt)
                if sol is None: fails += 1
            print(n, ov, 'fails/10', fails, 'time', (time.time() - t) / 10)
        hs, cs, bs = keyhash(codes, 0); sol = build(codes, int(n*1.08)+W, 0)
        assert all(query(sol, int(n*1.08)+W, h, c, b) for h, c, b in zip(hs.tolist(), cs.tolist(), bs.tolist()))
        other = rng.integers(0, 2**60, 20000, dtype=np.uint64); hs, cs, bs = keyhash(other, 0)
        print(' fp', np.mean([query(sol, int(n*1.08)+W, h, c, b) for h, c, b in zip(hs.tolist(), cs.tolist(), bs.tolist())]))
