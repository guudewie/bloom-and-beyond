exec(open('hyp2.py').read().split("base={4:.5")[0])
base={4:.5,6:.7,10:.8}
b0=ev(base)[0]; print('base',b0)
for n,(lo,hi) in [(6,(.3,.7)),(6,(.4,.7)),(6,(.5,.7)),(10,(.3,.8)),(10,(.4,.8)),(10,(.5,.8)),(10,(.6,.8)),(9,(.5,.9)),(5,(.5,.9)),(14,(.3,.6)),(16,(.3,.6))]:
    s,fr=ev(base,{n:band(lo,hi)})
    print(n,lo,hi,round(s-b0,4),round(fr,3),flush=True)
