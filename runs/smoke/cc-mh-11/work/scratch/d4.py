import sys;sys.path.insert(0,'scratch');sys.path.insert(0,'.')
from d3 import *
U4,g4,c4=D[4];U6,g6,c6=D[6]
def run2(V4,V6,T0=.99,B=50000,hi6=1.0):
    stop=g4[c4>=T0*n]
    c4m=np.where(c4>=T0*n,-1,c4)
    v4=np.sort(g4[np.argsort(-c4m,kind='stable')[:V4]])
    c6m=np.where(c6>=hi6*n,-1,c6)
    v6=np.sort(g6[np.argsort(-c6m,kind='stable')[:V6]])
    nb=B-V4-V6
    def pos4(u):
        out=np.full(len(u),-1,np.int64)
        i=np.minimum(np.searchsorted(v4,u),len(v4)-1);isv=v4[i]==u;out[isv]=i[isv]
        j=np.minimum(np.searchsorted(stop,u),len(stop)-1);iss=stop[j]==u
        r=~isv&~iss
        out[r]=V4+V6+((u[r]*M64(H[0]))>>M64(32)).astype(np.int64)%nb
        return out
    def pos6(u):
        out=np.full(len(u),-1,np.int64)
        if V6==0: return out
        i=np.minimum(np.searchsorted(v6,u),len(v6)-1);isv=v6[i]==u;out[isv]=V4+i[isv]
        return out
    M=np.zeros((n,B),bool)
    for k in range(n):
        p=pos4(U4[k]);M[k,p[p>=0]]=True
        if V6:
            p=pos6(U6[k]);M[k,p[p>=0]]=True
    def qpos(q):
        out=[pos4(codes(q,4))]
        if len(q)>=6 and V6: out.append(pos6(codes(q,6)))
        p=np.concatenate(out);return p[p>=0]
    return sim.score(M,qpos,False)
if __name__=="__main__":
    for V4,V6 in ((30000,0),(25000,5000),(20000,10000),(22000,0)):
        print(V4,V6);run2(V4,V6)
