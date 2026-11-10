import pyarrow.parquet as pq, numpy as np
f=pq.ParquetFile('/data/theStack/partitions_250kb/evolution_code/part-00000.parquet')
parts={}
order=[]
for i in range(f.num_row_groups):
    t=f.read_row_group(i,columns=['partition_id','file_number','text'])
    pid=t.column('partition_id').to_pylist(); fn=t.column('file_number').to_pylist(); tx=t.column('text').to_pylist()
    for a,b,c in zip(pid,fn,tx):
        if a not in parts: parts[a]=[]; order.append(a)
        parts[a].append((b,c))
print(len(parts), order[:10], sorted(order)==order)
# check file order monotonic
nonmono=sum(1 for p in parts.values() if [x[0] for x in p]!=sorted(x[0] for x in p))
print('nonmono',nonmono)
offs=[0]
with open('scratch/all.bin','wb') as out:
    for p in sorted(parts):
        b='\n'.join(c for _,c in parts[p]).encode()
        out.write(b); offs.append(offs[-1]+len(b))
np.save('scratch/offs.npy',np.array(offs,dtype=np.int64))
o=np.diff(offs); print(o.min(),o.mean(),o.max())
