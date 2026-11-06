from load import partitions
import pickle
s=[]
n=0
for i,p in enumerate(partitions()):
    n+=1
    if i%10==0: s.append(p)
print(n, len(s), sum(map(len,s))/len(s))
pickle.dump(s,open('sample10.pkl','wb'))
