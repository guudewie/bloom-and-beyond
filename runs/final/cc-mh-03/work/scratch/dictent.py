import pickle,numpy as np,importlib.util,hashlib
spec=importlib.util.spec_from_file_location('m','v5.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
ev=pickle.load(open('ev.pkl','rb'))
src=open('v5.py','rb').read(); sh=open(f"shared_{hashlib.md5(src.split(b'def build')[0]).hexdigest()[:10]}.bin",'rb').read()
tabs=m.parse_shared(sh); segs=m.layout(tabs)
# presence matrix over dict entries
keys=[];
for n,L,U in segs: keys.append((n,tabs[n][L-1]))
X=[]; act=[]
for t in ev:
    row=[]
    for n,k in keys:
        h=(m.uniq(m.hashes(t,n))>>np.uint64(32)).astype(np.uint32)
        row.append(np.isin(k,h))
    X.append(np.concatenate(row))
    s=m.build(t,sh); act.append(int.from_bytes(s[:2],'little')*8)
X=np.array(X); Ls=np.array([len(t) for t in ev])
p=X.mean(0).clip(1e-4,1-1e-4)
def H(q): q=np.clip(q,1e-6,1-1e-6); return -(X*np.log2(q)+(~X)*np.log2(1-q)).sum(1)
print('actual EF bits',np.mean(act))
print('per-entry p ideal',H(p[None,:]).mean())
# quantized bands of p (32 bands on logit)
lg=np.log(p/(1-p)); b=np.digitize(lg,np.linspace(lg.min(),lg.max(),33))
pb=np.array([p[b==i].mean() if (b==i).any() else .5 for i in range(35)])
print('32-band p',H(pb[b][None,:]).mean())
# length conditioned: lambda per entry
lam=-np.log(1-p)/Ls.mean()
q=1-np.exp(-lam[None,:]*Ls[:,None])
print('length-conditioned per-entry',H(q).mean())
