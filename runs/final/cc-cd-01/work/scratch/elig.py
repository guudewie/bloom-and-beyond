import sys; sys.path.insert(0,'scratch')
from common import *
def codes(b,n):
    buf=np.frombuffer(b,dtype=np.uint8); w=max(len(buf)-n+1,0)
    c=np.zeros(w,dtype=np.uint64)
    for j in range(n): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
S=list(range(0,9423,20))
U={n:[np.unique(codes(part(i),n)) for i in S] for n in (4,5,6,8)}
D={}
for n in U:
    g,c=np.unique(np.concatenate(U[n]),return_counts=True); df=c/len(S)
    D[n]=g[(df>=0.3)&(df<0.99)]
    print(n,len(D[n]))
mask=lambda n:np.uint64((1<<(8*n))-1)
def sub(keys,n,m,off): return (keys>>np.uint64(8*off))&mask(m)
for n,subs in [(6,[4]),(8,[4,6]),(8,[4]),(5,[4]),(6,[4,5]),(8,[4,5,6])]:
    tot=el=pres=0
    for j in range(0,len(S),3):
        ok=np.ones(len(D[n]),bool)
        for m in subs:
            for off in range(n-m+1):
                s=sub(D[n],n,m,off)
                inD=np.isin(s,D[m]); inP=np.isin(s,U[m][j])
                ok&=~inD|inP
        tot+=len(D[n]); el+=ok.sum(); pres+=np.isin(D[n],U[n][j]).sum()
    print(n,subs,'eligible frac',el/tot,'present frac',pres/tot)
