# Fast analytic simulator of the v5 design for a config of thetas.
import sys, pickle, importlib.util, time, math
sys.path.insert(0, 'scratch')
import numpy as np
spec = importlib.util.spec_from_file_location('m', 'scratch/v5.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
S = pickle.load(open('scratch/sim.pkl', 'rb'))
cells, allq, T, nq = pickle.load(open('scratch/truth.pkl', 'rb'))
d = m.Dict(*S['d'])
LENS = m.LENS; NL = len(LENS)
edf = S['entry_df']
offs = np.cumsum([0] + d.sizes)
bands = []
for l in range(NL):
    nc, na = S['stats'][l]; pa = (na + 0.5) / (nc + 1.0)
    bands.append(np.searchsorted(np.array(m.BAND_EDGES), pa, side='right') - 1)
pidx = S['pidx']
Tm = T[:nq][:, pidx]
NP = len(pidx)
pres_all = []
for j in range(NP):
    pres_all.append([np.unpackbits(S['P'][j][l])[:d.sizes[l] + 1].astype(bool) for l in range(NL)])
qs = allq[:nq]
# query entries per level (max dict) and 4-grams / 3-grams
q_entries = []  # list of (level, idx array)
q4 = []; q3 = []
for q in qs:
    buf = np.frombuffer(q, dtype=np.uint8)
    pos = d.positions(buf) if len(q) >= 4 else []
    q_entries.append([np.unique(p[p >= 0]) for p in pos] + [np.zeros(0, np.int64)] * (NL - len(pos)))
    q4.append(np.unique(m.codes_of(buf, 4)))
    q3.append(np.unique(m.codes_of(buf, 3)))
qe_flat = np.concatenate([np.concatenate([e + offs[l] for l, e in enumerate(es)]) for es in q_entries]).astype(np.int64)
qe_qid = np.concatenate([np.full(sum(len(e) for e in es), qi) for qi, es in enumerate(q_entries)]).astype(np.int64)
cellid = []
for ci, k in enumerate(sorted(cells)):
    cellid += [ci] * len(cells[k])
cellid = np.array(cellid)
# per partition: membership of each query 4-gram / 3-gram
all4 = np.unique(np.concatenate(q4)); all3 = np.unique(np.concatenate(q3))
in4 = np.array([np.isin(all4, S['c4s'][j]) for j in range(NP)])  # NP x |all4|
in3 = np.array([np.isin(all3, S['c3s'][j]) for j in range(NP)])
q4i = [np.searchsorted(all4, x) for x in q4]; q3i = [np.searchsorted(all3, x) for x in q3]
q4flat = np.concatenate(q4i); q4qid = np.concatenate([np.full(len(x), i) for i, x in enumerate(q4i)])
q3flat = np.concatenate(q3i); q3qid = np.concatenate([np.full(len(x), i) for i, x in enumerate(q3i)])
df4g, df4p = S['df4']; df3g, df3p = S['df3']
c4count = np.array([len(x) for x in S['c4s']])


def rice_cost(idx):
    if len(idx) == 0: return 0
    g = np.diff(np.r_[-1, idx]) - 1
    return min(int((g >> k).sum()) + len(g) * (1 + k) for k in range(0, 20))


def simulate(theta, tri_theta=None, tri_frac=0.0, budget=6250, verbose=False, shared_per_entry=3.0):
    sel = []
    for l in range(NL):
        s = edf[l] >= theta[l]
        if l:
            left, right = d.kids[l]
            s = s & sel[l - 1][left] & sel[l - 1][right]
        sel.append(s)
    nsel = sum(int(s.sum()) for s in sel)
    tri_cnt = 0
    if tri_theta is not None:
        tri_cnt = int((df3p >= tri_theta).sum())
    shared = nsel * shared_per_entry + tri_cnt * 2
    bud = budget - math.ceil(shared / 6926)
    members = [[np.flatnonzero(sel[l] & (bands[l] == b)) for b in range(m.NB)] for l in range(NL)]
    nonempty = sum(1 for l in range(NL) for b in range(m.NB) if len(members[l][b]))
    sel0 = d.codes4[sel[0]]
    q4nd_mask = ~np.isin(all4[q4flat], sel0)
    tri_set = df3g[df3p >= tri_theta] if tri_theta is not None else None
    q3nd_mask = ~np.isin(all3[q3flat], tri_set) if tri_theta is not None else None
    # items in the bloom per partition: c4 minus sel0
    prune = np.zeros((nq, NP))
    ebytes = []
    for j in range(NP):
        pres = pres_all[j]
        bits = 0
        for l in range(NL):
            cand = d.candidates(pres, l)
            for b in range(m.NB):
                mem = members[l][b]
                if not len(mem): continue
                mem = mem[cand[mem]]
                p = pres[l][mem]
                npres = int(p.sum())
                idx = np.flatnonzero(p) if npres <= len(p) - npres else np.flatnonzero(~p)
                bits += rice_cost(idx)
        hdr = nonempty * 1.6
        exact = math.ceil(bits / 8)
        ebytes.append(exact)
        room = bud - hdr - exact - 4
        nitems = c4count[j] - int(np.isin(sel0, S['c4s'][j], assume_unique=True).sum())
        tri_room = int(room * tri_frac); room4 = room - tri_room
        m4 = room4 * 8
        nk = max(1, min(8, round(m4 / max(nitems, 1) * math.log(2))))
        fp4 = (1 - math.exp(-nk * nitems / m4)) ** nk
        if tri_theta is not None and tri_frac > 0:
            n3 = len(S['c3s'][j]) - int(np.isin(tri_set, S['c3s'][j]).sum())
            m3 = tri_room * 8
            nk3 = max(1, min(8, round(m3 / max(n3, 1) * math.log(2))))
            fp3 = (1 - math.exp(-nk3 * n3 / m3)) ** nk3
        absent_glob = np.concatenate([~pres[l][:-1] & sel[l] for l in range(NL)])
        ex = np.bincount(qe_qid[absent_glob[qe_flat]], minlength=nq) > 0
        miss4 = ~in4[j][q4flat] & q4nd_mask
        a4 = np.bincount(q4qid[miss4], minlength=nq)
        pp = fp4 ** a4
        if tri_theta is not None and tri_frac > 0:
            miss3 = ~in3[j][q3flat] & q3nd_mask
            pp = pp * fp3 ** np.bincount(q3qid[miss3], minlength=nq)
        pr = np.where(ex, 1.0, 1 - pp)
        pr[Tm[:, j]] = 0
        prune[:, j] = pr
    res = []
    for ci in range(12):
        rows = cellid == ci
        res.append(prune[rows].sum() / (~Tm[rows]).sum())
    if verbose:
        print('exact bytes', np.mean(ebytes), 'nsel', nsel, 'shared~', int(shared))
    return float(np.mean(res)), res


if __name__ == '__main__':
    import json
    th = json.loads(sys.argv[1])
    t = time.time()
    sc, res = simulate(th, verbose=True)
    names = [f'{k[0]}{k[1][:2]}' for k in sorted(cells)]
    print(round(sc, 4), ' '.join(f'{a}={b:.3f}' for a, b in zip(names, res)), round(time.time() - t, 1))
