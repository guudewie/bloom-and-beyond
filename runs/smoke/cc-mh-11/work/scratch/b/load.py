import pyarrow.parquet as pq,glob,pickle,collections
parts=collections.OrderedDict()
for f in sorted(glob.glob('/data/wikipedia/partitions_250kb/military_history_train/*')):
    t=pq.read_table(f).to_pydict()
    for p,x in zip(t['partition_id'],t['text']): parts.setdefault(p,[]).append(x)
L=[ "\n".join(v).encode() for v in parts.values()]
print(len(L),sum(map(len,L))/len(L))
pickle.dump(L[::10],open('scratch/b/train_s.pkl','wb'))  # 693
pickle.dump(L[5::10],open('scratch/b/eval_s.pkl','wb'))
