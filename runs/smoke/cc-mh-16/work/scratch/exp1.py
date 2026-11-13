from lab import *
rng=np.random.default_rng(0)
trainq=rng.random(NQ)<0.5; valid=cellid>=0
def cost(p):
    p=np.clip(p,0.5/nS,1-0.5/nS)
    return np.where(p<0.25,p*(np.log2(1/p)+2),np.where(p>0.75,(1-p)*(np.log2(1/(1-p))+2),1.0))
# candidates
cands=[]  # (n, gidx)
tq=np.where(trainq&valid)[0]
ncell=np.bincount(cellid[tq],minlength=12)
skS=(~TS).sum(1)
w=np.zeros(NQ); w[tq]=1/(12*ncell[cellid[tq]]*np.maximum(skS[tq],1))
U=(~TS).copy(); U[~(trainq&valid)]=False
inv={}  # (n,g)->list of q
for n in NS:
    for q in tq:
        for g in set(slots[n][q].tolist()): inv.setdefault((n,g),[]).append(q)
print('cands',len(inv))
def gain(key):
    n,g=key; qs=inv[key]; a=~pres[n][g,:nS]
    return float((w[qs]@(U[qs]&a).sum(1)))
heap=[]
for key in inv:
    n,g=key; c=float(cost(dfS[n][g])); ga=gain(key)
    if ga>0: heap.append((-ga/c,key,ga,c))
heapq.heapify(heap); print('heap',len(heap))
sel=[]; tot=0
while heap and tot<60000:
    r,key,ga,c=heapq.heappop(heap)
    g2=gain(key)
    if g2<=0: continue
    if heap and -g2/c > heap[0][0]+1e-15 and g2<ga*0.999:
        heapq.heappush(heap,(-g2/c,key,g2,c)); continue
    n,g=key; a=~pres[n][g,:nS]; qs=inv[key]; U[qs]&=~a
    tot+=c; sel.append((key,c,g2))
pickle.dump(sel,open('scratch/sel1.pkl','wb'))
# evaluate at budgets on held-out queries & partitions S2
def evalsel(sel,budget):
    det=np.zeros((NQ,len(S2)),dtype=bool); tot=0; hist={}
    chosen={n:np.zeros(len(dfS[n]),dtype=bool) for n in NS}
    for key,c,g in sel:
        if tot+c>budget: break
        tot+=c; chosen[key[0]][key[1]]=True; hist[key[0]]=hist.get(key[0],0)+1
    for n in NS:
        ab=~pres[n][:,nS:]
        for q in range(NQ):
            s=slots[n][q]; s=s[chosen[n][s]]
            if len(s): det[q]|=ab[s].any(0)
    return det,hist
for B in (5000,10000,20000,30000,45000,60000):
    det,hist=evalsel(sel,B)
    show(score(det,TS2,trainq),'B=%d train-q'%B); show(score(det,TS2,~trainq),'B=%d heldout'%B); print(sorted(hist.items()))
