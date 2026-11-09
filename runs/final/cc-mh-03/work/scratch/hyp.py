from sim4 import *
def band(lo,hi,r=1.0): return np.where((TH[:-1]>=lo-1e-9)&(TH[:-1]<hi-1e-9),r,0.0)
dic={4:.5,6:.7,10:.8}
base={4:band(0,.5),15:band(.3,.6),3:band(0,.03,3)}
def cost(R): return sum((res[n]['sdf'][:(ti(dic[n]) if n in dic else NB)]*R[n][:(ti(dic[n]) if n in dic else NB)]).sum()*1.06 for n in R)
b0=evaluate4(dic,base,budget_bits=1e9); print('base',round(b0,4),round(cost(base)))
for n in (5,7,8,9,11,12,13,14,16):
    for lo,hi in ((.2,.5),(.3,.6),(.4,.8),(.5,.9)):
        R=dict(base); R[n]=band(lo,hi)
        s=evaluate4(dic,R,budget_bits=1e9); c=cost(R)-cost(base)
        print(n,lo,hi,'gain',round(s-b0,4),'cost',round(c),'gain/kbit',round((s-b0)/c*1000,4),flush=True)
