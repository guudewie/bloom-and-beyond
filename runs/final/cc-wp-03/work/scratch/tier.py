exec(open('xorm.py').read().split("cur={4:")[0])
BE=[0]+list(M1.B)+[1.01]
def grp(n,lo,hi):
    return [M1.gi(n,b) for b in range(10) if BE[b]>=lo-1e-9 and BE[b+1]<=hi+1e-9]
def tscore(M_,blocks,m=5290*8,ovh=1.053):
    # blocks: list of list of (gidx, r)
    P=M_.K.shape[0]; G=M_.G
    se=np.zeros((P,G)); rv=np.ones(G)
    rem=np.full(P,m/ovh)
    for blk in blocks:
        gi=[g for g,r in blk]; rr=np.array([r for g,r in blk],float)
        for g,r in blk: rv[g]=r
        need=M_.K[:,gi]@rr
        frac=np.clip(rem/np.maximum(need,1e-9),0,1)
        se[:,gi]=frac[:,None]; rem=np.maximum(rem-need,0)
    c=(1-se)+se*np.power(0.5,rv)[None,:]
    lc=np.log(np.maximum(c,1e-30))
    E=np.einsum('qpg,pg->qp',M_.Af,lc)
    sk=np.where(M_.NC,1-np.exp(E),0)
    r=np.array([sk[M_.cell==c].sum()/M_.NC[M_.cell==c].sum() for c in range(len(M_.keys))]); r[M_.ci]=0.95
    return r.mean()
def ev(blocks): return round(np.mean([tscore(M_,blocks) for M_ in (M1,M2)]),4)
T0=[(g,1) for g in grp(3,0,0.003)]+[(g,2) for g in grp(4,0,0.003)]
T1=[(g,1) for g in grp(4,0.003,0.5)+grp(6,0.35,0.7)]
print('cur',ev([T0,T1]))
extras={'4 .5-.7':grp(4,0.5,0.7),'6 .2-.35':grp(6,0.2,0.35),'6 .7-.9':grp(6,0.7,0.9),'5 .2-.5':grp(5,0.2,0.5),'5 .5-.9':grp(5,0.5,0.9),
 '8 .2-.5':grp(8,0.2,0.5),'8 .5-.9':grp(8,0.5,0.9),'3 .003-.2':grp(3,0.003,0.2),'10 .2-.9':grp(10,0.2,0.9),'12 .2-.9':grp(12,0.2,0.9),'5 0-.003':grp(5,0,0.003),'5 .003-.03':grp(5,0.003,0.03)}
for nm,g in extras.items(): print('+',nm,ev([T0,T1,[(x,1) for x in g]]))
# order within T1
T1a=[(g,1) for g in grp(4,0.003,0.5)]; T1b=[(g,1) for g in grp(6,0.35,0.7)]
print('4 then 6',ev([T0,T1a,T1b])); print('6 then 4',ev([T0,T1b,T1a]))
print('bands asc',ev([T0]+[[(g,1)] for g in grp(4,0.003,0.5)]+[T1b]))
print('bands desc',ev([T0]+[[(g,1)] for g in grp(4,0.003,0.5)[::-1]]+[T1b]))
blocks=[T0,T1]; base=ev(blocks)
cands={nm:[(x,1) for x in g] for nm,g in extras.items()}
for nm,g in [('6 .5-.7?',[]),('16 .2-.9',grp(16,0.2,0.9)),('6 .1-.2',grp(6,0.1,0.2)),('8 .1-.2',grp(8,0.1,0.2))]:
    if g: cands[nm]=[(x,1) for x in g]
used=[]
for step in range(4):
    best=None
    for nm,b in cands.items():
        if nm in used: continue
        v=ev(blocks+[b])
        if best is None or v>best[0]: best=(v,nm)
    print(step,best,flush=True)
    if best[0]<=base+5e-4: break
    base=best[0]; used.append(best[1]); blocks=blocks+[cands[best[1]]]
print(used)
