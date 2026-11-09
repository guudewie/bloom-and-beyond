import sys, time, pickle, importlib.util, hashlib, os, numpy as np, random
path=sys.argv[1]
spec=importlib.util.spec_from_file_location('m',path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
ev=pickle.load(open('ev.pkl','rb')); Q,truth=pickle.load(open('queries.pkl','rb'))
src=open(path,'rb').read()
trainsrc = src.split(b'def build')[0]
key=hashlib.md5(trainsrc).hexdigest()[:10]
cf=f'shared_{key}.bin'
if hasattr(m,'train'):
    if os.path.exists(cf): shared=open(cf,'rb').read()
    else:
        from load import partitions
        t0=time.time(); shared=m.train(t for _,t in partitions()); print('train s',round(time.time()-t0,1))
        open(cf,'wb').write(shared)
else: shared=b''
budget=6250-(-(-len(shared)//6926))
t0=time.time(); S=[m.build(t,shared) for t in ev]; bt=time.time()-t0
print('shared',len(shared),'budget',budget,'max',max(map(len,S)),'build s/part',round(bt/len(ev),3))
assert max(map(len,S))<=budget
t0=time.process_time(); tot=0; cells={}; bad=0; calls=0
for key2,qs in Q.items():
    rs=[]
    for q,tr in zip(qs,truth[key2]):
        ans=np.array([m.may_contain(s,q,shared) for s in S]); calls+=len(S)
        bad+=int((tr & ~ans).sum())
        sk=(~tr).sum()
        if sk: rs.append((~ans & ~tr).sum()/sk)
    cells[key2]=np.mean(rs)
at=time.process_time()-t0
# soundness probe
rng=random.Random(5); pb=0
for i in range(3000):
    t=ev[rng.randrange(len(ev))]; L=rng.randint(1,32); s=rng.randrange(len(t)-L)
    q=t[s:s+L]
    try: q.decode()
    except: continue
    j=rng.randrange(len(ev))
    if not m.may_contain(S[j],q,shared) and q in ev[j]: pb+=1
    if not m.may_contain(S[ev.index(t)] if False else S[[k for k in range(len(ev)) if ev[k] is t][0]],q,shared): pb+=1
print('UNSOUND' if bad or pb else 'sound', bad, pb, 'answer us/call', round(at/calls*1e6,1))
for L in (6,10,16): print(L,' '.join(f"{g}:{cells[(L,g)]:.3f}" for g in ('absent','rare','medium','common')))
print('SCORE',round(np.mean(list(cells.values())),4))
