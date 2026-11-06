import pickle,numpy as np,sys,time,importlib.util,os
S=pickle.load(open('sample10.pkl','rb'))
cells=pickle.load(open('queries.pkl','rb'))
if os.path.exists('truth.pkl'): truth=pickle.load(open('truth.pkl','rb'))
else:
    truth={k:np.array([[q in p for p in S] for q in v]) for k,v in cells.items()}
    pickle.dump(truth,open('truth.pkl','wb'))
spec=importlib.util.spec_from_file_location('m',sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
full = 'full' in sys.argv[2:]
for a in sys.argv[2:]:
    if '=' in a:
        k,v=a.split('='); setattr(m,k,eval(v))
t=time.time()
if hasattr(m,'train'):
    if full:
        from load import partitions; shared=m.train(partitions())
    else: shared=m.train(iter(S))
else: shared=b''
print('train %.1fs shared %d'%(time.time()-t,len(shared)))
lim=6250-(-(-len(shared)//6926))
t=time.time(); sums=[m.build(p,shared) for p in S]; bt=time.time()-t
print('build %.1fs per500 %.0fs  max size %d lim %d'%(bt,bt/len(S)*500,max(map(len,sums)),lim))
assert max(map(len,sums))<=lim
t=time.time(); tot=[];viol=0; calls=0
for k in sorted(cells):
    sc=[]
    for q,tr in zip(cells[k],truth[k]):
        r=np.array([m.may_contain(s,q,shared) for s in sums]); calls+=len(sums)
        viol+=int((~r & tr).sum())
        pot=(~tr).sum()
        if pot: sc.append((~r & ~tr).sum()/pot)
    tot.append(np.mean(sc)); print(k,'%.3f'%np.mean(sc))
qt=time.time()-t
# soundness probes: random substrings of length 1..32
rng=np.random.default_rng(5)
for _ in range(300):
    j=rng.integers(len(S)); p=S[j]; L=int(rng.integers(1,33)); i=int(rng.integers(len(p)-L))
    q=p[i:i+L]
    if not m.may_contain(sums[j],q,shared): viol+=1
print('SCORE %.4f violations %d query time per call %.1fus (x8.3M = %.0fs)'%(np.mean(tot),viol,qt/calls*1e6,qt/calls*8.3e6))
