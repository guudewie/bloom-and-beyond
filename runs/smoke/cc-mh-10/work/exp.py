import pickle,numpy as np,random,sys,math,importlib
parts=pickle.load(open('scratch/parts.pkl','rb'))[::2][:400]
random.seed(1)
cache='scratch/q.pkl'
try: Q=pickle.load(open(cache,'rb'))
except Exception:
    import collections
    # doc sets via python 'in' on sample candidates
    Q={}
    for L in (6,10,16):
        cands=[]
        for _ in range(6000):
            p=random.choice(parts); i=random.randrange(len(p)-L)
            s=p[i:i+L]
            try: s.decode()
            except: continue
            if b'\0' in s: continue
            cands.append(s)
        cands=list(dict.fromkeys(cands))
        # popular ones: also from first partition's frequent
        res={'absent':[],'rare':[],'medium':[],'common':[]}
        for s in cands:
            c=sum(s in p for p in parts)/len(parts)
            g='rare' if c<=.01 else 'medium' if c<=.2 else 'common'
            res[g].append(s)
        # absent: splice
        for _ in range(3000):
            a=random.choice(parts);b=random.choice(parts)
            i=random.randrange(len(a)-L);j=random.randrange(len(b)-L)
            h=L//2
            s=a[i:i+h]+b[j:j+L-h]
            try: s.decode()
            except: continue
            if b'\0' in s: continue
            if not any(s in p for p in parts): res['absent'].append(s)
        Q[L]={k:v[:40] for k,v in res.items()}
        print(L,{k:len(v) for k,v in res.items()})
    pickle.dump(Q,open(cache,'wb'))
def run(mod):
    shared=mod.train(iter(parts))
    sums=[mod.build(p,shared) for p in parts]
    tot=[]
    for L in Q:
        for g,qs in Q[L].items():
            sk=pos=0
            for q in qs:
                for s,p in zip(sums,parts):
                    contains=q in p
                    m=mod.may_contain(s,q,shared)
                    assert m or not contains
                    if not contains:
                        pos+=1; sk+= (not m)
            sc=sk/pos if pos else float('nan')
            tot.append(sc); print(L,g,len(qs),round(sc,3))
    print('mean',np.nanmean(tot))
if __name__=='__main__':
    run(importlib.import_module(sys.argv[1]))
