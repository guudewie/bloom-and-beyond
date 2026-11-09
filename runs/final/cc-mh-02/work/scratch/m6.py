from model import *
loadH()
D={16:dict_top(16,0.2,0.9,8000),10:dict_top(10,0.2,0.9,4000),6:dict_top(6,0.2,0.9,2000)}
# classes: buckets of c
edges=[0,1,2,4,7,14,35,70,139,208,313,348]
NB=len(edges)-1
K={n:np.zeros(NB,int) for n in NS}
K[4][:9]=1; K[5][:1]=1
def kfun(n,c):
    b=np.searchsorted(edges,c,side='right')-1
    return K[n][b] if n in K else np.zeros(len(c))
best=evaluate2(D,kfun)
print('start',best,flush=True)
for it in range(3):
    for n in [4,5,6,8,10]:
        for b in range(NB):
            for d in (+1,-1):
                old=K[n][b]
                if old+d<0 or old+d>6: continue
                K[n][b]=old+d
                s=evaluate2(D,kfun)
                if s>best+1e-4: best=s; print(n,b,K[n][b],'%.4f'%s,flush=True)
                else: K[n][b]=old
    print('iter',it,best,{n:K[n].tolist() for n in K},flush=True)
evaluate2(D,kfun,verbose=True)
