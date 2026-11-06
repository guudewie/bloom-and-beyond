import sys, glob, numpy as np, pyarrow.parquet as pq
sys.path.insert(0, ".")
import summary as S
f = sorted(glob.glob("/data/wikipedia/partitions_250kb/dev_military_history/*.parquet"))[0]
tb = pq.read_table(f, columns=["partition_id", "text"]).to_pydict()
parts = {}
for p, x in zip(tb["partition_id"], tb["text"]):
    parts.setdefault(p, []).append(x)
print("partitions in file", len(parts))
for p in list(parts)[:5]:
    b = "\n".join(parts[p]).encode()
    print(p, len(b), "distinct 4-grams", len(np.unique(S.codes_of(b))))
