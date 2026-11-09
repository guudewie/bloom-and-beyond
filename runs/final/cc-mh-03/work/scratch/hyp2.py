from sim4 import *
def band(lo,hi,r=1.0): return np.where((TH[:-1]>=lo-1e-9)&(TH[:-1]<hi-1e-9),r,0.0)
def tot(dic,R,ov=1.0):
    d=sum(res[n]['sH'][ti(th):].sum() for n,th in dic.items())*ov
    f=sum((res[n]['sdf'][:(ti(dic[n]) if n in dic else NB)]*R[n][:(ti(dic[n]) if n in dic else NB)]).sum()*1.06 for n in R)
    return d+f
B=49900-60*8
def adjust(dic,R):
    # scale 4-gram unit fraction to fill budget exactly (fractional units)
    base=tot(dic,{k:v for k,v in R.items() if k!=4})
    c4=tot({},{4:R[4]}) if False else (res[4]['sdf'][:ti(dic.get(4,9))]*R[4][:ti(dic.get(4,9))]).sum()*1.06
    fr=min(1,max(0,(B-base)/c4)); R2=dict(R); R2[4]=R[4]*fr; return R2,fr
def ev(dic,extra={}):
    R={4:band(0,dic.get(4,1.01)),15:band(.3,.6),3:band(0,.03,3)}; R.update(extra)
    R2,fr=adjust(dic,R)
    return evaluate4(dic,R2,budget_bits=1e9),fr
base={4:.5,6:.7,10:.8}
print('base',ev(base))
for n,ths in [(4,[.4,.45,.6]),(6,[.6,.65,.75,.8]),(10,[.6,.7,.9]),(5,[.7,.8,.9]),(8,[.7,.8,.9]),(9,[.7,.8]),(12,[.7,.8]),(15,[.6,.7,.8]),(16,[.6,.7]),(3,[.3,.5,.7])]:
    for th in ths:
        d=dict(base); d[n]=th
        print(n,th,ev(d),flush=True)
