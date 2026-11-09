import sys; sys.argv=[0]
exec(open('scratch/sched.py').read().split("if __name__")[0])
setup({16:8000,10:4000,6:2000})
cur=np.zeros(nC); sched=[cur.copy()]
base=score([cur],cap_bits=1e12)
cost=Ncnt.mean(0)
for step in range(80):
    best=None
    for ci in range(nC):
        if cur[ci]>=5 or cost[ci]<1: continue
        nxt=cur.copy(); nxt[ci]+=1
        s=score([nxt],cap_bits=1e12)
        r=(s-base)/cost[ci]
        if best is None or r>best[0]: best=(r,ci,s)
    cur=cur.copy(); cur[best[1]]+=1; sched.append(cur); base=best[2]
    rows=(Ncnt@cur).mean()
    print(step,classes[best[1]],'uncapped %.4f rows %.0f capped %.4f'%(base,rows,score(sched)),flush=True)
score(sched,verbose=True)
np.save('scratch/sched.npy',np.array(sched))
