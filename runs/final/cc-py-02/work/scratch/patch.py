s=open('scratch/genq.py').read()
s=s.replace('''def df(q):
    return sum(1 for p in corpus if q in p)''','''def df(q,cap):
    d=0
    for p in corpus:
        if q in p:
            d+=1
            if d>cap: return d
    return d''')
s=s.replace('''    d=df(q); g=grp(d)''','''    open_=[g for g in ('absent','rare','medium','common') if len(cells[(L,g)])<want]
    if not open_: continue
    cap = 0 if open_==['absent'] else (int(0.01*C) if set(open_)<={'absent','rare'} else (int(0.2*C) if 'common' not in open_ else C))
    d=df(q,cap); g=grp(d)''')
open('scratch/genq.py','w').write(s)
