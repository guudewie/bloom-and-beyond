import sys;sys.path.insert(0,'scratch');sys.path.insert(0,'.')
import d3
from d3 import *
def run6(V4,V6,d1,SA,KA,SB,B=50000,T0=.99,verbose=False,dropmid=False):
    U4,g4,c4=D[4];U6,g6,c6=D[6]
    stop=g4[c4>=T0*n]
    c4m=np.where(c4>=T0*n,-1,c4)
    v4=np.sort(g4[np.argsort(-c4m,kind='stable')[:V4]])
    v6=np.sort(g6[np.argsort(-c6,kind='stable')[:V6]])
    offA=V4+V6; offB=offA+SA
    assert offB+SB<=B
    # df lookup for 4grams
    def pos4(u):
        res=[]
        i=np.minimum(np.searchsorted(v4,u),len(v4)-1);isv=v4[i]==u
        res.append(i[isv])
        j=np.minimum(np.searchsorted(stop,u),len(stop)-1);iss=stop[j]==u
        r=~isv&~iss;ur=u[r]
        k=np.minimum(np.searchsorted(g4,ur),len(g4)-1);dfr=c4[k]/n
        rare=dfr<d1
        a=ur[rare]
        for h in range(KA):
            res.append(offA+((a*M64(H[h%3]+2*h*h+h))>>M64(29)).astype(np.int64)%SA)
        if not dropmid and SB>0:
            res.append(offB+((ur[~rare]*M64(H[0]))>>M64(32)).astype(np.int64)%SB)
        return np.concatenate(res)
    def pos6(u):
        i=np.minimum(np.searchsorted(v6,u),len(v6)-1);isv=v6[i]==u;return V4+i[isv]
    M=np.zeros((n,B),bool)
    for k in range(n):
        M[k,pos4(U4[k])]=True;M[k,pos6(U6[k])]=True
    def qpos(q):
        o=[pos4(codes(q,4))]
        if len(q)>=6:o.append(pos6(codes(q,6)))
        return np.concatenate(o)
    return sim.score(M,qpos,verbose)
if __name__=="__main__":
    for args in ((20000,10000,.05,12000,3,8000),(20000,10000,.02,10000,3,10000),(20000,10000,.1,14000,3,6000)):
        print(args);run6(*args,verbose=True)
