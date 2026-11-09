exec(open('dbg.py').read().split('S2=')[0])
idx=list(range(693))
S2=[m2.build(ev[j],s2) for j in idx]; S3=[m3.build(ev[j],s3) for j in idx]
for key in [(16,'common')]:
  r2=[];r3=[]
  for q,tr in zip(Q[key],truth[key]):
    a2=np.array([m2.may_contain(s,q,s2) for s in S2]); a3=np.array([m3.may_contain(s,q,s3) for s in S3])
    sk=~tr[idx]
    if sk.sum(): r2.append((~a2&sk).sum()/sk.sum()); r3.append((~a3&sk).sum()/sk.sum())
  r2=np.array(r2); r3=np.array(r3); print(key, r2.mean(), r3.mean()); 
  o=np.argsort(r3-r2)[:3]; print(o, r2[o], r3[o])
q=Q[(16,'common')][1]; print(q, truth[(16,'common')][1].mean())
print(m3._query(q,kmap))
j=[i for i in range(693) if not truth[(16,'common')][1][i]][0]
print(j, m3._decode(S3[j],segs)[1], len(S3[j]))
