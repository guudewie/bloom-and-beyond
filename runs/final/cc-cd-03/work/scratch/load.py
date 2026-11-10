import numpy as np, pickle, importlib.util, glob
spec=importlib.util.spec_from_file_location('m','summary.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
offs=np.load('scratch/offs.npy'); data=open('scratch/all.bin','rb').read()
cand,rows=pickle.load(open('scratch/collect_3_3000_4:40000-6:20000-8:12000.pkl','rb'))
shared=m._pack(*m._cluster(cand,rows)); S=m._parse(shared)
ns=[]
for i in range(0,9423,10):
    ns.append(len(m._minimizers(m.codes_of(data[offs[i]:offs[i+1]],4),S)))
ns=np.array(ns); mm=S['bloom']
print('n mean %.0f p10 %.0f p50 %.0f p90 %.0f m %d'%(ns.mean(),*np.percentile(ns,[10,50,90]),mm))
bl=1-np.exp(-ns/mm)
def xor(n,ov):
    b=mm/n/ov
    if b<1: return 1-np.exp(-n/mm)
    r=np.floor(b); a=b-r
    return (1-a)*2**-r+a*2**-(r+1)
for ov in (1.13,1.23):
    x=np.array([min(xor(n,ov),1-np.exp(-n/mm)) for n in ns])
    print(ov,'bloom FPR mean %.3f  xor-mix FPR mean %.3f'%(bl.mean(),x.mean()))
acc,seen=pickle.load(open('scratch/count_3_4-5-6-7-8-10.pkl','rb'))
g,c=acc[4]; 
tot=np.zeros(6)
edges=[0,0.004,0.01,0.02,0.05,0.2,1.01]
for i in range(0,9423,100):
    mi=m._minimizers(m.codes_of(data[offs[i]:offs[i+1]],4),S)
    at=np.minimum(np.searchsorted(g,mi),len(g)-1); d=np.where(g[at]==mi,c[at]/seen,0)
    tot+=np.histogram(d,edges)[0]
print('bloom items by df band',dict(zip(edges[1:],(tot/95).round())))
