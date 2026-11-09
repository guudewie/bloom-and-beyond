import pyarrow.parquet as pq,glob,collections,numpy as np,time
t0=time.time()
parts=collections.OrderedDict()
allc=[];ids=[]
def codes_of(data,n):
    buf=np.frombuffer(data,dtype=np.uint8);w=max(len(buf)-n+1,0)
    c=np.zeros(w,dtype=np.uint64)
    for j in range(n): c|=buf[j:j+w].astype(np.uint64)<<np.uint64(8*j)
    return c
def flush(pid,rows):
    t="\n".join(rows).encode();u=np.unique(codes_of(t,4));allc.append(u.astype(np.uint32));ids.append(np.full(len(u),pid,np.uint16))
cur=None;rows=[]
for f in sorted(glob.glob('/data/wikipedia/partitions_250kb/military_history_train/*')):
    d=pq.read_table(f).to_pydict()
    for p,x in zip(d['partition_id'],d['text']):
        if p!=cur:
            if cur is not None: flush(cur,rows)
            cur=p;rows=[]
        rows.append(x)
flush(cur,rows)
G=np.concatenate(allc);I=np.concatenate(ids);print(len(allc),len(G),time.time()-t0)
np.save('scratch/b/G4.npy',G);np.save('scratch/b/I4.npy',I)
g,c=np.unique(G,return_counts=True)
print('distinct',len(g))
for T in (1,2,3,5,8,16,32,70,200):
    m=c<=T;print(T,'grams',m.sum(),'pairs',c[m].sum())
