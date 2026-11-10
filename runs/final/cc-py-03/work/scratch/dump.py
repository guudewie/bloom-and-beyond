import pyarrow.parquet as pq, numpy as np, glob
out=open('all.bin','wb'); offs=[0]; ids=[]
cur=None; buf=[]
def flush():
    if cur is None: return
    b='\n'.join(buf).encode(); out.write(b); offs.append(offs[-1]+len(b)); ids.append(cur)
for fn in sorted(glob.glob('/data/theStack/partitions_250kb/python_train/*.parquet')):
    f=pq.ParquetFile(fn)
    for rg in range(f.num_row_groups):
        t=f.read_row_group(rg,columns=['partition_id','file_number','text'])
        p=t.column(0).to_pylist(); fnum=t.column(1).to_pylist(); tx=t.column(2).to_pylist()
        for a,b,c in zip(p,fnum,tx):
            if a!=cur:
                flush(); cur=a; buf=[]
            buf.append(c)
flush()
np.save('offs.npy',np.array(offs)); np.save('ids.npy',np.array(ids))
print(len(ids), offs[-1])
