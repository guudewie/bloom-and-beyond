from model import *
loadH()
import itertools, sys
sys.argv=[0,'[]']
exec(open('scratch/m3.py').read().split('for D,B in')[0].split('import sys')[1])
best=[]
import random; R=random.Random(0)
D0={16:(0.2,0.9,8000),10:(0.2,0.9,4000),6:(0.2,0.9,2000)}
for B in [{4:0.6},{4:0.6,5:0.003},{4:0.4,5:0.01},{4:0.3,5:0.003},{4:0.6,6:0.003},{4:0.5,5:0.003,6:0.003},{4:0.3,5:0.01,6:0.003},{4:0.2,5:0.05},{4:0.6,8:0.003}]:
    print(B,end=' '); s=evaluate(*mk(D0,B),verbose=False)
