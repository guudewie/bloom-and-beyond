# precompute presence of every query gram (n in NS) in train-sample S and eval-sample S2 partitions
import numpy as np, pickle, time
offs=np.load('scratch/offs.npy'); mm=np.memmap('scratch/all.bin',dtype=np.uint8,mode='r')
D=pickle.load(open('scratch/queries.pkl','rb')); NP=len(offs)-1
M=np.uint64(0x9E3779B97F4A7C15)
def hashes(buf,L):
    w=len(buf)-L+1
    if w<=0: return np.zeros(0,dtype=np.uint64)
    h=np.zeros(w,dtype=np.uint64)
    for j in range(L): h=h*M+buf[j:j+w].astype(np.uint64)
    return h
S=np.arange(0,NP,20); S2=np.arange(7,NP,35); PS=np.concatenate([S,S2])
NS=(2,3,4,5,6,7,8,10,12,16)
out={'S':S,'S2':S2,'NS':NS}
qall=[]; 
for L in (6,10,16): qall+=D['q'][L]
G={}   # n -> sorted unique gram hashes ; slots: per query array of indices
for n in NS:
    hs=[hashes(np.frombuffer(q,dtype=np.uint8),n) for q in qall]
    u=np.unique(np.concatenate(hs)); G[n]=u
    out[('slots',n)]=[np.searchsorted(u,h) for h in hs]
    out[('pres',n)]=np.zeros((len(u),len(PS)),dtype=bool)
    out[('cnt',n)]=np.zeros(len(PS),dtype=np.int64)
t0=time.time()
for pi,k in enumerate(PS):
    buf=np.asarray(mm[offs[k]:offs[k+1]])
    for n in NS:
        ph=np.unique(hashes(buf,n)); out[('cnt',n)][pi]=len(ph)
        out[('pres',n)][:,pi]=np.isin(G[n],ph)
    if pi%100==0: print(pi,time.time()-t0,flush=True)
for n in NS: out[('pres',n)]=np.packbits(out[('pres',n)],axis=1)
pickle.dump(out,open('scratch/pre.pkl','wb'),protocol=4)
