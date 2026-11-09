from fill2 import *
import io, contextlib
def fill_quiet(dic):
    R0={4:np.where(np.arange(NB)<ti(dic.get(4,9)),1.0,0)}
    with contextlib.redirect_stdout(io.StringIO()):
        R,s=run(dic,R0,49900-60*8,steps=25,maxn=17)
    return R,s
base={4:.5,6:.7,10:.8}
R,bs=fill_quiet(base); print('base',bs,flush=True)
variants=[]
for n,ths in [(4,[.4,.6,.7]),(6,[.6,.8,.9,None]),(10,[.7,.9,None]),(3,[.2,.4]),(5,[.7,.8,.9]),(8,[.7,.8,.9]),(9,[.8,.9]),(15,[.7,.9]),(16,[.6,.8]),(12,[.8,.9])]:
    for th in ths:
        d=dict(base)
        if th is None: d.pop(n,None)
        else: d[n]=th
        R,s=fill_quiet(d)
        print(n,th,round(s,4),flush=True)
