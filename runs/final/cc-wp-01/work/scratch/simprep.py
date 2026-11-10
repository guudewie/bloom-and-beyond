# Build a maximal dictionary (low theta) with per-entry df + cond stats, and per-partition presence for eval.
import sys, pickle, importlib.util, time
sys.path.insert(0, 'scratch')
from common import *
spec = importlib.util.spec_from_file_location('m', 'scratch/v5.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
LOW = 0.15
m.THETA = (LOW,) * len(m.LENS)
LENS = m.LENS
t0 = time.time()
# stage A: df of 3..8 grams on sampled partitions
SA = list(range(0, 6926, 20))   # 347 partitions
acc = {n: [] for n in (3, 4, 5, 6, 7, 8)}
for c, i in enumerate(SA):
    buf = np.frombuffer(part(i), dtype=np.uint8)
    for n in acc:
        acc[n].append(np.unique(m.codes_of(buf, n)))
    if (c + 1) % 40 == 0:
        for n in acc: acc[n] = [m._count(acc[n])]
cnt = len(SA)
dfs = {}
for n in acc:
    g, cc = m._count(acc[n]); dfs[n] = (g, cc / cnt)
print('stage A', time.time() - t0, flush=True)
d = m._select_short({n: [(dfs[n][0], (dfs[n][1] * cnt).round().astype(np.int32))] for n in acc}, cnt)
# df per entry for levels 0..4: map codes
entry_df = []
g, p = dfs[4]; entry_df.append(p[m._find(g, d.codes4)])
# recover codes of higher short levels in index order
codes_lv = [d.codes4]
for l in range(1, 5):
    s = np.uint64(d.sizes[l - 1]); left = (d.pairs[l - 1] // s).astype(np.int64); right = (d.pairs[l - 1] % s).astype(np.int64)
    n = LENS[l]
    cd = codes_lv[-1][left] | ((codes_lv[-1][right] >> np.uint64(8 * (n - 2))) << np.uint64(8 * (n - 1)))
    codes_lv.append(cd)
    g, p = dfs[n]; at = m._find(g, cd); assert (at >= 0).all(); entry_df.append(p[at])
# long levels from other partitions
SB = list(range(7, 6926, 20))
for level in range(5, len(LENS)):
    accl = []
    for c, i in enumerate(SB):
        buf = np.frombuffer(part(i), dtype=np.uint8)
        pos = d.positions(buf, upto=level)
        prev = pos[level - 1]; dd = LENS[level] - LENS[level - 1]
        lft, rgt = prev[:len(prev) - dd], prev[dd:]
        ok = (lft >= 0) & (rgt >= 0)
        key = lft[ok].astype(np.uint64) * np.uint64(d.sizes[level - 1]) + rgt[ok].astype(np.uint64)
        accl.append(np.unique(key))
        if (c + 1) % 40 == 0: accl = [m._count(accl)]
    g, cc = m._count(accl); p = cc / len(SB)
    keep = p >= LOW
    d = m.Dict(d.codes4, d.pairs + [g[keep]]); entry_df.append(p[keep])
    print('level', LENS[level], keep.sum(), time.time() - t0, flush=True)
# cond stats on another sample
SC = list(range(13, 6926, 20))
stats = [(np.zeros(s), np.zeros(s)) for s in d.sizes]
for i in SC:
    pres = d.presence(np.frombuffer(part(i), dtype=np.uint8))
    for l in range(len(LENS)):
        cand = d.candidates(pres, l); stats[l][0][:] += cand; stats[l][1][:] += cand & ~pres[l][:-1]
print('cond', time.time() - t0, flush=True)
# eval presence
EV = list(range(0, 6926, 7)); pidx = list(range(0, len(EV), 3))
P = []; items = []; c4s = []
for j in pidx:
    buf = np.frombuffer(part(EV[j]), dtype=np.uint8)
    pr = d.presence(buf)
    P.append([np.packbits(x) for x in pr])
    c4 = np.unique(m.codes_of(buf, 4)); c4s.append(c4)
    c3 = np.unique(m.codes_of(buf, 3)); items.append(c3)
print('eval', time.time() - t0, flush=True)
pickle.dump(dict(d=(d.codes4, d.pairs), entry_df=entry_df, stats=stats, P=P, c4s=c4s, c3s=items, pidx=pidx, df3=dfs[3], df4=dfs[4]), open('scratch/sim.pkl', 'wb'), protocol=4)
print('done', time.time() - t0)
