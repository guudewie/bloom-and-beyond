import numpy as np, pickle, sys
sys.path.insert(0,'scratch/v'); from v1 import hashes
d=np.memmap('scratch/all.bin',np.uint8,'r'); offs=np.load('scratch/offs.npy')
Q=pickle.load(open('scratch/queries.pkl','rb')); EV=Q['EV']
E=np.array([0,1,2,4,7,14,35,70,139,208,313,348]); NB=len(E)-1
z4=np.load('scratch/st4.npz'); g4=z4['g']; c4=z4['c']
def cnt(g,c,h):
    at=np.minimum(np.searchsorted(g,h),len(g)-1); return np.where(g[at]==h,c[at],0)
def binof(c): return np.searchsorted(E,c,side='right')-1
NN=[5,6,8]
ST={n:np.load(f'scratch/st{n}.npz') for n in NN}
Hf=np.zeros((len(EV),len(NN),NB,NB),np.int32)
for pi,i in enumerate(EV):
    t=np.asarray(d[offs[i]:offs[i+1]])
    cc4=cnt(g4,c4,hashes(t,4))
    for k,n in enumerate(NN):
        w=len(t)-n+1
        m4=cc4[:w].copy()
        for j in range(1,n-3): m4=np.minimum(m4,cc4[j:j+w])
        h=hashes(t,n); u,idx=np.unique(h,return_index=True)
        cn=cnt(ST[n]['g'],ST[n]['c'],u)
        np.add.at(Hf[pi,k],(binof(cn),binof(m4[idx])),1)
    if pi%100==0: print(pi,flush=True)
np.save('scratch/hfeat.npy',Hf)
# subgram features
Z=np.load('scratch/pres.npz'); sq=Z['sub_q']; sn=Z['sub_n']; sh=Z['sub_h']
qs=pickle.load(open('scratch/qs.pkl','rb'))
m4s=np.zeros(len(sq),np.int64)
# recompute by query
pos=0
for qi,(key,q) in enumerate(qs):
    b=np.frombuffer(q,np.uint8); cq=cnt(g4,c4,hashes(b,4))
    for n in [4,5,6,8,10,12,16]:
        w=len(b)-n+1
        for s in range(max(w,0)):
            m4s[pos]=cq[s:s+n-3].min() if len(cq) else 0; pos+=1
assert pos==len(sq)
np.save('scratch/subm4.npy',m4s)
