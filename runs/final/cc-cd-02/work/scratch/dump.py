import pyarrow.parquet as pq, numpy as np
t=pq.read_table('/data/theStack/partitions_250kb/evolution_code/part-00000.parquet',columns=['partition_id','file_number','text'])
pid=t['partition_id'].to_numpy(); fn=t['file_number'].to_numpy()
print('sorted pid', np.all(np.diff(pid)>=0))
texts=t['text'].to_pylist()
out=open('scratch/all.bin','wb'); offs=[0]
start=0; n=len(pid)
i=0
while i<n:
    j=i
    while j<n and pid[j]==pid[i]: j+=1
    b='\n'.join(texts[i:j]).encode('utf-8')
    out.write(b); offs.append(offs[-1]+len(b)); i=j
np.save('scratch/offs.npy',np.array(offs,dtype=np.int64))
print(len(offs)-1, offs[-1])
