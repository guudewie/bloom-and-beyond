import pickle,numpy as np
E=pickle.load(open('scratch/b/eval_s.pkl','rb'));Q=pickle.load(open('scratch/b/q.pkl','rb'))
E=E[:300]
for n in (3,4,5,6,8):
    sets=[set(t[i:i+n] for i in range(len(t)-n+1)) for t in E]
    out=[]
    for L in (6,10,16):
        row=[]
        for c,qs in Q[L].items():
            r=[]
            for q in qs:
                has=[q in x for x in E];lack=len(E)-sum(has)
                if not lack: continue
                gs=[q[i:i+n] for i in range(len(q)-n+1)]
                if not gs: r.append(0);continue
                rej=sum(1 for s,h in zip(sets,has) if not h and any(g not in s for g in gs))
                r.append(rej/lack)
            row.append(np.mean(r))
        out.append(' '.join('%.2f'%x for x in row))
    print(n,' | '.join(out),flush=True)
