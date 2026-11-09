exec(open('dbg.py').read().split('S2=')[0])
S2=[m2.build(t,s2) for t in ev[:200]]; S3=[m3.build(t,s3) for t in ev[:200]]
tot2=tot3=0
for q in Q[(16,'common')]:
    i2=m2._query(q,km2)[0]; i3=m3._query(q,kmap)[0]
    for j in range(200):
        d2=m2._decode(S2[j],m2._shared_info(s2)[0])[0]; d3=m3._decode(S3[j],segs)[0]
        a2=all((d2[i>>3]>>(i&7))&1 for i in i2); a3=all((d3[i>>3]>>(i&7))&1 for i in i3)
        tot2+=not a2; tot3+=not a3
print(tot2,tot3)
