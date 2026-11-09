from sim4 import *
def run(dic, R0, budget_bits, steps=40, maxn=17):
    dbits=sum(res[n]['sH'][ti(th):].sum() for n,th in dic.items())*1.12
    R={n:np.zeros(NB) for n in range(3,17)}; R.update({k:v.copy() for k,v in R0.items()})
    used=sum((res[n]['sdf'][:(ti(dic[n]) if n in dic else NB)]*R[n][:(ti(dic[n]) if n in dic else NB)]).sum()*1.06 for n in R)
    avail=budget_bits-dbits
    base=evaluate4(dic,R,budget_bits=1e9)
    print('start',round(base,4),'dict',round(dbits),'used',round(used),'avail',round(avail))
    for step in range(steps):
        best=None
        for n in range(3,maxn):
            lim=ti(dic[n]) if n in dic else NB
            for b in range(lim):
                c=res[n]['sdf'][b]*1.06
                if c<30: continue
                R2={k:v.copy() for k,v in R.items()}; R2[n][b]+=1
                s=evaluate4(dic,R2,budget_bits=1e9)
                g=(s-base)/c
                if best is None or g>best[0]: best=(g,n,b,s,c)
        g,n,b,s,c=best
        frac=min(1,(avail-used)/c)
        if frac<=0: break
        R[n][b]+=frac; used+=c*frac
        base=evaluate4(dic,R,budget_bits=1e9)
        print(step,'n',n,'band',TH[b],'r',R[n][b],'cost',round(c),'used',round(used),'score',round(base,4),flush=True)
    return R,base
if __name__=='__main__':
    import sys
    dic={4:.5,6:.7,10:.8}
    R0={4:np.where(np.arange(NB)<ti(.5),1.0,0)}
    run(dic,R0,49900-48*8)
