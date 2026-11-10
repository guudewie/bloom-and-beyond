import numpy as np, pickle
from common import *
S_eval,out,truth=pickle.load(open('queries2.pkl','rb'))
ST=list(range(0,6926,20)); NT=len(ST)
LV=[3,4,5,6,7,8,10,12,16]; B=np.array([0.003,0.01,0.03,0.1,0.2,0.35,0.5,0.7,0.9])  # band = searchsorted
def raw(buf,n):
    if n>8: return grams(buf,n) if len(buf)>=n else np.zeros(0,np.uint64)
    w=len(buf)-n+1
    if w<=0: return np.zeros(0,np.uint64)
    h=np.zeros(w,dtype=np.uint64)
    for j in range(n): h|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return h
DG={};DC={}
for n in LV:
    g,c=np.unique(np.concatenate([np.unique(raw(parr(i),n)) for i in ST]),return_counts=True)
    m=c/NT>B[0]; DG[n]=g[m]; DC[n]=c[m]/NT
    print(n,len(DG[n]),flush=True)
def band(cs,n):
    i=np.searchsorted(DG[n],cs); i[i>=len(DG[n])]=0
    f=np.where(DG[n][i]==cs,DC[n][i],0.0)
    return np.searchsorted(B,f,side='left')
EV=S_eval[::4]; evcol=[S_eval.index(i) for i in EV]
NB=len(B)+1; G=len(LV)*NB
K=np.zeros((len(EV),G))
keys=sorted(out); Q=[(k,q) for k in keys for q in out[k]]
QK=[]
for k,q in Q:
    d={}
    for li,n in enumerate(LV):
        cs=np.unique(raw(np.frombuffer(q,np.uint8),n))
        if len(cs): d[n]=(cs, li*NB+band(cs,n))
    QK.append(d)
A=np.zeros((len(Q),len(EV),G),np.int16); CONT=np.zeros((len(Q),len(EV)),bool)
for e,i in enumerate(EV):
    b=parr(i)
    for li,n in enumerate(LV):
        u=np.unique(raw(b,n)); bd=band(u,n)
        K[e,li*NB:(li+1)*NB]=np.bincount(bd,minlength=NB)
        for qi,d in enumerate(QK):
            if n not in d: continue
            cs,gi=d[n]; j=np.searchsorted(u,cs); j[j>=len(u)]=0
            ab=u[j]!=cs
            np.add.at(A[qi,e],gi[ab],1)
    for qi,(k,q) in enumerate(Q): CONT[qi,e]=truth[k][out[k].index(q),evcol[e]]
    print(e,flush=True) if e%25==0 else None
cell=np.array([keys.index(k) for k,q in Q])
pickle.dump((LV,B,K,A,CONT,cell,keys),open('/tmp/simB2.pkl','wb'),protocol=4)
