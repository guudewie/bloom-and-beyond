# simulated query set: random-position substrings, exact df over all partitions
import numpy as np, time, pickle
rng=np.random.default_rng(1)
offs=np.load('scratch/offs.npy'); mm=np.memmap('scratch/all.bin',dtype=np.uint8,mode='r')
NP=len(offs)-1; M=np.uint64(0x9E3779B97F4A7C15)
def hashes(buf,L):
    w=len(buf)-L+1; h=np.zeros(w,dtype=np.uint64)
    for j in range(L): h=h*M+buf[j:j+w].astype(np.uint64)
    return h
NC=3000
Q={}
for L in (6,10,16):
    qs=set()
    while len(qs)<NC:
        p=int(rng.integers(0,offs[-1]-L)); k=np.searchsorted(offs,p,side='right')-1
        if p+L>offs[k+1]: continue
        b=bytes(mm[p:p+L])
        try: b.decode()
        except: continue
        qs.add(b)
    Q[L]=sorted(qs)
# absent candidates: mutate one char / splice
letters=b'abcdefghijklmnopqrstuvwxyz'
A={}
for L in (6,10,16):
    a=[]
    for i,b in enumerate(Q[L][:1200]):
        if i%2==0:
            j=int(rng.integers(0,L)); c=bytearray(b)
            if c[j]<128: c[j]=letters[int(rng.integers(0,26))]
            a.append(bytes(c))
        else:
            o=Q[L][int(rng.integers(0,NC))]; j=int(rng.integers(2,L-1)); c=b[:j]+o[j:]
            try: c.decode(); a.append(c)
            except: pass
    A[L]=sorted(set(a)-set(Q[L]))
truth={}
allq={L:Q[L]+A[L] for L in Q}
qh={L:np.array([int(hashes(np.frombuffer(q,dtype=np.uint8),L)[0]) for q in allq[L]],dtype=np.uint64) for L in Q}
T={L:np.zeros((len(allq[L]),NP),dtype=bool) for L in Q}
t0=time.time()
for k in range(NP):
    buf=np.asarray(mm[offs[k]:offs[k+1]])
    for L in Q:
        T[L][:,k]=np.isin(qh[L],hashes(buf,L))
    if k%500==0: print(k,time.time()-t0,flush=True)
pickle.dump({'q':allq,'T':{L:np.packbits(T[L],axis=1) for L in Q},'nreal':NC},open('scratch/queries.pkl','wb'))
for L in Q:
    df=T[L].mean(1)
    print(L,'real: absent',(df[:NC]==0).sum(),'rare',((df[:NC]>0)&(df[:NC]<=.01)).sum(),'med',((df[:NC]>.01)&(df[:NC]<=.2)).sum(),'com',(df[:NC]>.2).sum(), 'mut absent',(df[NC:]==0).sum(),len(df)-NC)
    for lo,hi in ((0.01,0.2),(0.2,1.1)):
        m=(df[:NC]>lo)&(df[:NC]<=hi); print('  potential',lo,1-df[:NC][m].mean())
