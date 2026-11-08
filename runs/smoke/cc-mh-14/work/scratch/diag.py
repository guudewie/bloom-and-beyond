import sys, importlib, ast, numpy as np, math
sys.path.insert(0,'scratch'); from load import load
P=load(); E=np.load('scratch/E.npy')
m=importlib.import_module(sys.argv[1])
for k,v in ast.literal_eval(sys.argv[2]).items(): setattr(m,k,v)
sh=m.train(P[i] for i in E)
md=m.model(sh)
print('shared',len(sh),'levels',[(lv[0],lv[2]) for lv in md.lv])
for i in E[::700]:
    s=m.build(P[i],sh)
    ns=int.from_bytes(s[:2],'little')
    print(len(P[i]),'dict bytes',ns,'bloom bytes',len(s)-2-ns)
# per-level cost without cap
sh_, order = m._sorted_hash(md)
tot=np.zeros(len(md.lv))
for i in E[::700]:
    text=P[i]
    present=m._present(text, sh_, order, md.D, sorted(md.dict_ns))
    prev=0
    for li in range(len(md.lv)):
        unk=set((lj,c) for lj in range(li+1,len(md.lv)) for c in range(md.ncls))
        b=len(m.encode_dict(md,present,unk))
        tot[li]+=b-prev; prev=b
print('bytes per level',tot/len(E[::700]))
