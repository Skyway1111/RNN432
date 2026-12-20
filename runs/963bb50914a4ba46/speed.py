from common import *
x=gen(5606104,16384)
test=gen(5606105,16)
for i in range(12):
    s=initial(5606000+i)
    h=[]
    for j in range(0,len(x),512):
        train(s,j,x[j:j+512])
        h.append(score(s,test)[1])
    t=clock(h,16384)
    print(i,'T',t if t<15872 else '>=15872','4,6,8,10,12,14,16',np.round(np.asarray(h[7::4])/16384,4),flush=True)
