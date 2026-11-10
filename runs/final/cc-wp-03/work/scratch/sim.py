import numpy as np, pickle, sys, time
from common import *
S_eval,out,truth=pickle.load(open('queries.pkl','rb'))
ST=list(range(0,6926,20)); NT=len(ST)
LV=[1,2,3,4,5,6]
def raw(buf,n):
    w=len(buf)-n+1; h=np.zeros(w,dtype=np.uint64)
    for j in range(n): h|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return h
def sets(i): 
    b=parr(i); return {n:np.unique(raw(b,n)) for n in LV}
t=time.time()
TR=[sets(i) for i in ST]
D={};C={}
for n in LV:
    g,c=np.unique(np.concatenate([x[n] for x in TR]),return_counts=True)
    D[n]=g[c>=2]
pre={};suf={}
for n in LV[1:]:
    m=np.uint64((1<<(8*(n-1)))-1)
    pre[n]=np.searchsorted(D[n-1],D[n]&m); suf[n]=np.searchsorted(D[n-1],D[n]>>np.uint64(8))
def present(s,n):
    u=s[n]; idx=np.searchsorted(u,D[n]); idx[idx>=len(u)]=0; return u[idx]==D[n]
PRES=[{n:present(s,n) for n in LV} for s in TR]
print('train sets %.0fs'%(time.time()-t),{n:len(D[n]) for n in LV},flush=True)
del TR
pickle.dump((D,pre,suf,PRES),open('/tmp/simstate.pkl','wb'),protocol=4)
