from sim import *
import time
B=6249*8
mode={(4,b):(0,1) for b in range(NB-1)}
t=time.time(); best=evaluate(mode,{0:B})[0]; print(time.time()-t)
opts=[None,(0,1),(0,2)]
for it in range(2):
    for n in NS:
        for b in range(NB):
            cur=mode.get((n,b))
            for o in opts:
                if o==cur: continue
                m=dict(mode); m[(n,b)]=o
                s=evaluate(m,{0:B})[0]
                if s>best+1e-4:
                    best=s; mode=m; cur=o
                    print(it,n,b,o,round(best,4),flush=True)
print(mode)
evaluate(mode,{0:B},True)
pickle.dump(mode,open('mode_s2.pkl','wb'))
