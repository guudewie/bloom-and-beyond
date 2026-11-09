from sim4 import *
import sys
def cost(n,b,dic):
    return res[n]['sdf'][b]*1.06
def run(dic, budget_bits=49900-48*8, steps=60, verbose=True):
    dbits=sum(res[n]['sH'][ti(th):].sum() for n,th in dic.items())*1.12
    avail=budget_bits-dbits
    R={n:np.zeros(NB) for n in range(3,17)}
    used=0; base=evaluate4(dic,R,budget_bits=1e9)
    hist=[]
    for step in range(steps):
        best=None
        for n in range(3,17):
            lim=ti(dic[n]) if n in dic else NB
            # candidate: +1 layer on a contiguous band range [0,b] (rare-first) or single band
            for b in range(lim):
                c=res[n]['sdf'][b]*1.06
                if c<50 or used+c>avail: continue
                R2={k:v.copy() for k,v in R.items()}; R2[n][b]+=1
                if R2[n][b]>4: continue
                s=evaluate4(dic,R2,budget_bits=1e9)
                g=(s-base)/c
                if best is None or g>best[0]: best=(g,n,b,s,c)
        if best is None: break
        g,n,b,s,c=best
        R[n][b]+=1; used+=c; base=s
        hist.append((n,b,int(R[n][b]),round(c),round(s,4)))
        if verbose: print(step,'n',n,'band',TH[b],'r',int(R[n][b]),'cost',round(c),'used',round(used),'score',round(s,4),flush=True)
    return R,base
if __name__=='__main__':
    dic={3:0.03,4:.5,6:.7,10:.8}
    dic={4:.5,6:.7,10:.8}
    run(dic)
