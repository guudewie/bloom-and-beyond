import sys, os, time, pickle, importlib.util
sys.path.insert(0, 'scratch')
import numpy as np
from common import *
Q, EVAL, truth = pickle.load(open(os.environ.get('QF','scratch/qB.pkl'), 'rb'))
def load(path):
    spec = importlib.util.spec_from_file_location('prog', path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def run(path, train_step=1, shared=None, verbose=True):
    m = load(path)
    t = time.time()
    if shared is None:
        shared = m.train(part(i) for i in range(0, NP, train_step)) if hasattr(m, 'train') else b''
    tt = time.time() - t
    t = time.time(); S = [m.build(part(p), shared) for p in EVAL]; tb = time.time() - t
    budget = 6250 - -(-len(shared) // 9423)
    mx = max(len(s) for s in S)
    t = time.time()
    ans = np.ones(truth.shape, bool)
    for k, q in enumerate(Q):
        qq = q[2]
        for j, s in enumerate(S):
            ans[k, j] = m.may_contain(s, qq, shared)
    ta = time.time() - t
    viol = (~ans & truth).sum()
    cells = {}
    for k, q in enumerate(Q):
        cells.setdefault((q[0], q[1]), []).append(k)
    scores = {}
    for c, ks in cells.items():
        skippable = (~truth[ks]).sum(); skipped = (~ans[ks]).sum()
        scores[c] = skipped / max(skippable, 1)
    fit = np.mean(list(scores.values()))
    if verbose:
        print(f'{path}: fit={fit:.4f} viol={viol} shared={len(shared)} max={mx}/{budget} train={tt:.1f}s build={tb:.1f}s/{len(EVAL)} ans={ta:.1f}s/{ans.size}')
        print('  ' + ' '.join(f'{c[0]}/{c[1][:3]}={v:.3f}' for c, v in sorted(scores.items())))
    return fit, scores, shared
if __name__ == '__main__':
    step = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    run(sys.argv[1], step)
