import numpy as np, pickle, heapq, time
D=pickle.load(open('scratch/queries.pkl','rb')); P=pickle.load(open('scratch/pre.pkl','rb'))
NPART=6926; S=P['S']; S2=P['S2']; NS=P['NS']; nS=len(S)
qall=[]; cell=[]; Tfull=[]
for L in (6,10,16):
    qs=D['q'][L]; T=np.unpackbits(D['T'][L],axis=1)[:,:NPART].astype(bool); df=T.mean(1); nreal=D['nreal']
    g=np.where(df==0,0,np.where(df<=.01,1,np.where(df<=.2,2,3)))
    g[:nreal][df[:nreal]==0]=-1; g[nreal:][df[nreal:]>0]=-1
    qall+=qs; cell+=[(L,x) for x in g]; Tfull.append(T)
Tfull=np.concatenate(Tfull); NQ=len(qall)
cellid=np.array([ -1 if c[1]<0 else (6,10,16).index(c[0])*4+c[1] for c in cell])
TS=Tfull[:,S]; TS2=Tfull[:,S2]
pres={n:np.unpackbits(P[('pres',n)],axis=1)[:,:len(S)+len(S2)].astype(bool) for n in NS}
slots={n:P[('slots',n)] for n in NS}
dfS={n:pres[n][:,:nS].mean(1) for n in NS}
names=['abs','rare','med','com']
def score(det, T, qmask=None):
    """det[q,P] bool or float prob of skip; returns per-cell mean share and overall"""
    out=np.zeros(12)
    for c in range(12):
        m=cellid==c
        if qmask is not None: m=m&qmask
        sk=(~T[m]); num=(det[m]*sk).sum(1); den=sk.sum(1); ok=den>0
        out[c]=(num[ok]/den[ok]).mean()
    return out
def show(sc,label=''):
    print(label,'score %.4f |'%sc.mean(),' | '.join(' '.join('%.2f'%x for x in sc[i*4:i*4+4]) for i in range(3)),flush=True)
