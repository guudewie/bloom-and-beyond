from sim import *
B=6249*8
# baseline: 4-grams, all bands except top (c>=991) -> seg0 k=1
mode={(4,b):(0,1) for b in range(NB-1)}
print('baseline',evaluate(mode,{0:B},True)[0])
mode={(4,b):(0,1) for b in range(NB)}
print('nostop',evaluate(mode,{0:B},True)[0])
