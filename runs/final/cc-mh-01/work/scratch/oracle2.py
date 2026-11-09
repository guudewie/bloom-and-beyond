import pickle, numpy as np, re
S=pickle.load(open('sample.pkl','rb'))[::3]
Q=pickle.load(open('queries.pkl','rb'))
W=re.compile(rb'[A-Za-z0-9\x80-\xff]+')
ws=[set(W.findall(p)) for p in S]
print('distinct words/part',np.mean([len(w) for w in ws]))
g4=[set(p[i:i+4] for i in range(len(p)-3)) for p in S]
def inner(q):
    out=[]
    for m in W.finditer(q):
        if m.start()>0 and m.end()<len(q): out.append(m.group())
    return out
for (L,g),qs in sorted(Q.items()):
    r1=[];r2=[]
    for q in qs[:60]:
        iw=inner(q); grams=[q[i:i+4] for i in range(L-3)]
        pot=a=b=0
        for p,w,G in zip(S,ws,g4):
            if q in p: continue
            pot+=1
            x=any(t not in w for t in iw); y=any(t not in G for t in grams)
            a+=x; b+= x or y
        if pot: r1.append(a/pot); r2.append(b/pot)
    print(L,g,'words',round(np.mean(r1),3),'words+4g',round(np.mean(r2),3))
