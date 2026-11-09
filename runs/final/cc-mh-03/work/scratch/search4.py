from sim4 import *
import copy, pickle
dic={4:.5,6:.7,10:.8}; R={4:np.ones(NB)}
bs=evaluate4(dic,R)
THS=[float(t) for t in TH[1:-1]]
for sweep in range(6):
    improved=False
    # r moves
    for n in range(3,17):
        for b in range(NB):
            for r in (0,1,2,3):
                R2={k:v.copy() for k,v in R.items()}
                if n not in R2: R2[n]=np.zeros(NB)
                if R2[n][b]==r: continue
                R2[n][b]=r
                s=evaluate4(dic,R2)
                if s>bs+1e-5: bs,R,improved=s,R2,True
    # dict moves
    for n in range(3,17):
        for th in THS+[None]:
            d=dict(dic)
            if th is None: d.pop(n,None)
            else: d[n]=th
            s=evaluate4(d,R)
            if s>bs+1e-5: bs,dic,improved=s,d,True
    print(sweep,round(bs,4),dic,{n:r.astype(int).tolist() for n,r in R.items() if r.any()},flush=True)
    pickle.dump((dic,R),open('best4.pkl','wb'))
    if not improved: break
evaluate4(dic,R,verbose=True)
