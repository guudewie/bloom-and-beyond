# build df tables for n-gram hashes over eval set E (all partitions except Qset)
import numpy as np, sys, time
sys.path.insert(0, 'scratch'); from load import load
P = load(); N = len(P)
rng = np.random.default_rng(1)
idx = rng.permutation(N); Qset = idx[:500]; E = np.sort(idx[500:])
np.save('scratch/E.npy', E); np.save('scratch/Qset.npy', Qset)
B = np.uint64(0x9E3779B97F4A7C15 | 1)


def hashes(b, n):
    a = np.frombuffer(b, np.uint8).astype(np.uint64); w = len(a) - n + 1
    h = np.zeros(w, np.uint64)
    for j in range(n): h = h * B + a[j:j + w] + np.uint64(1)
    return h


NB = 16
for n in [int(x) for x in sys.argv[1:]]:
    t = time.time()
    buckets = [[] for _ in range(NB)]
    for i in E:
        u = np.unique(hashes(P[i], n))
        b = (u >> np.uint64(60)).astype(np.int64)
        cuts = np.searchsorted(b, np.arange(NB + 1))
        for k in range(NB): buckets[k].append(u[cuts[k]:cuts[k + 1]])
    allg = []; allc = []
    for k in range(NB):
        g, c = np.unique(np.concatenate(buckets[k]), return_counts=True); buckets[k] = None
        allg.append(g); allc.append(c.astype(np.uint16))
    g = np.concatenate(allg); c = np.concatenate(allc)
    np.save(f'scratch/df{n}_g.npy', g); np.save(f'scratch/df{n}_c.npy', c)
    print(n, len(g), time.time() - t, flush=True)
