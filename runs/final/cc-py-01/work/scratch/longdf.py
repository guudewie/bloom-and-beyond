import sys; sys.path.insert(0,'scratch')
from common import *
S=list(range(0,9423,31)); N=len(S)
for n in [5,6,8,10,12,16]:
    g,c=np.unique(np.concatenate([np.unique(hgrams(part(i),n)) for i in S]),return_counts=True)
    p=c/N
    out=[n]
    for t in [0.05,0.1,0.2,0.3,0.5]:
        m=p>=t; pp=np.clip(p[m],1e-6,1-1e-6); H=-(pp*np.log2(pp)+(1-pp)*np.log2(1-pp))
        out.append(f't{t}: {m.sum()} H{H.sum():.0f}')
    print(*out,flush=True)
