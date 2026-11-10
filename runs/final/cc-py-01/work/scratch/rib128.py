import numpy as np, time
def keyhash(codes, salt):
    h = (codes + np.uint64(salt)) * np.uint64(0x9E3779B97F4A7C15); h ^= h >> np.uint64(29)
    h2 = h * np.uint64(0xBF58476D1CE4E5B9); h2 ^= h2 >> np.uint64(32)
    h3 = h2 * np.uint64(0x94D049BB133111EB); h3 ^= h3 >> np.uint64(29)
    h4 = h3 * np.uint64(0xD6E8FEB86659FD93); h4 ^= h4 >> np.uint64(31)
    return (h >> np.uint64(32)), h2 | np.uint64(1), h4, ((h3 >> np.uint64(40)) & np.uint64(1))
def build(codes, m, salt, W):
    hs, c1, c2, bs = keyhash(codes, salt)
    starts = ((hs * np.uint64(m - W + 1)) >> np.uint64(32)).tolist()
    rows = [0] * m; rhs = [0] * m
    if W == 128: cs = [a | (b << 64) for a, b in zip(c1.tolist(), c2.tolist())]
    else: cs = c1.tolist()
    for s, c, b in zip(starts, cs, bs.tolist()):
        while True:
            r = rows[s]
            if r == 0: rows[s] = c; rhs[s] = b; break
            c ^= r; b ^= rhs[s]
            if c == 0:
                if b: return None
                break
            tz = (c & -c).bit_length() - 1; s += tz; c >>= tz
    return True
rng = np.random.default_rng(1)
for W in [64, 128]:
    for n in [8000, 20000]:
        codes = np.unique(rng.integers(0, 2**60, n, dtype=np.uint64))
        for ov in [1.01, 1.02, 1.03, 1.04, 1.05]:
            m = int(n * ov) + W; t = time.time()
            ok = sum(build(codes, m, s, W) is not None for s in range(8))
            print(W, n, ov, 'ok/8', ok, round((time.time() - t) / 8, 3))
