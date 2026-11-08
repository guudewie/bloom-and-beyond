import sys, importlib, ast, numpy as np
sys.path.insert(0,'scratch'); from load import load
import importlib.util
P=load()
spec=importlib.util.spec_from_file_location('m',sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sh=m.train(iter(P[::7]))
rng=np.random.default_rng(5); bad=0
for i in rng.choice(len(P),15,replace=False):
    p=P[i]; s=m.build(p,sh)
    for _ in range(3000):
        L=int(rng.integers(1,33)); st=int(rng.integers(0,len(p)-L))
        q=p[st:st+L]
        if not m.may_contain(s,q,sh): bad+=1; print('BAD',i,q)
print('bad',bad)
