from model import *
loadH()
edges=[0,1,2,4,7,14,35,70,139,208,313,348]
K4=np.array([1,1,1,1,1,1,1,1,1,0,0])
def kfun(n,c):
    b=np.searchsorted(edges,c,side='right')-1
    return K4[b] if n==4 else np.zeros(len(c))
D={n:dict_top(n,0.2,0.9,k) for n,k in {16:8000,10:4000,6:2000}.items()}
for tb in [49900,62000,75000,100000]:
    print(tb, '%.4f'%evaluate2(D,kfun,total_bits=tb))
