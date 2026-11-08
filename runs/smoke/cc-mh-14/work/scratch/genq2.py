import numpy as np, sys, pickle
sys.path.insert(0, 'scratch'); from load import load
from index_h import hashes
P = load()
E = np.load('scratch/E.npy'); Qset = np.load('scratch/Qset.npy'); NE = len(E)
PER = int(sys.argv[1]) if len(sys.argv) > 1 else 200
rng = np.random.default_rng(7)
out = {'E': E, 'Q': Qset}


def ok(p, s, L):
    if (p[s] & 0xC0) == 0x80: return False
    if s + L < len(p) and (p[s + L] & 0xC0) == 0x80: return False
    q = p[s:s + L]
    return len(q) == L and b'\x00' not in q


for L in [6, 10, 16]:
    g = np.load(f'scratch/df{L}_g.npy'); c = np.load(f'scratch/df{L}_c.npy')

    def df(h):
        at = np.minimum(np.searchsorted(g, h), len(g) - 1)
        return np.where(g[at] == h, c[at], 0)
    cells = {k: [] for k in ['absent', 'rare', 'medium', 'common']}
    while min(len(v) for v in cells.values()) < PER:
        if len(cells['absent']) < PER:
            i = Qset[rng.integers(len(Qset))]; p = P[i]
            h = hashes(p, L); pos = rng.integers(0, len(h), 200); d = df(h[pos])
            for s, dd in zip(pos, d):
                if dd == 0 and ok(p, s, L) and len(cells['absent']) < PER:
                    cells['absent'].append((p[s:s + L], 0)); break
        i = E[rng.integers(NE)]; p = P[i]
        h = hashes(p, L); pos = rng.integers(0, len(h), 30); d = df(h[pos])
        for s, dd in zip(pos, d):
            if not ok(p, s, L): continue
            k = 'rare' if dd <= 0.01 * NE else 'medium' if dd <= 0.2 * NE else 'common'
            if len(cells[k]) < PER:
                cells[k].append((p[s:s + L], int(dd)))
                break  # one per partition draw, to mimic independent sampling
    print(L, {k: len(v) for k, v in cells.items()}, flush=True)
    out[L] = cells
pickle.dump(out, open('scratch/queries.pkl', 'wb'))
