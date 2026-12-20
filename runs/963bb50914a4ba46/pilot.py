from common import *

def pilot(count, t=10240, d=4096, u=19456, m=10240):
    print('DEV only n',count,'fork',t,'dose',d,'complement',u,'virtual',m)
    x=gen(5606100,24576)
    trials=gen(5606101,m)
    a,b=x[t:t+d],x[u:u+d]
    test=[gen(k,16) for k in (5606102,5606103)]
    def pressure(s):
        return np.stack((score(s,a)[0],score(s,b)[0]))
    def virtual(k):
        s=initial(k)
        train(s,0,trials)
        return pressure(s)
    def make(z):
        return (z[0]<z[1]).copy()
    def contrast(q,flip):
        return np.where(flip,q[1]-q[0],q[0]-q[1]).mean(dtype='d')
    def block(s,h,x0,x1):
        z=s.copy()
        y=list(h)
        start=len(y)*512
        for j in range(start,x1,512):
            chunk=x0[j-start:j-start+512]
            train(z,j,chunk)
            y.append([int(score(z,p)[1]) for p in test])
        return z,y
    def run(s,h,flip):
        early,late=exchange(a,b,flip)
        state,c=block(s,h,early,t+d)
        state,c=block(state,c,x[t+d:u],u)
        state,c=block(state,c,late,u+d)
        state,c=block(state,c,x[u+d:],24576)
        z=np.asarray(c).sum(1)
        return [clock(z,32768),*(round(i/32768,5) for i in z[np.array([t+d,t+d+1024,16384,u,24576])//512-1])]
    tt=cpu()
    ref=sum(virtual(5606200+j) for j in range(6))/6
    print('Reference CPU',cpu()-tt,flush=True)
    for i in range(0,count,2):
        xx=[make(virtual(5606000+j)-ref) for j in (i,i+1)]
        for l in (0,1):
            start=cpu()
            s,h=block(initial(5606000+i+l),[],x,t)
            actual=pressure(s)
            other=make(actual-ref)
            print('i',i+l,'prefix',sum(h[-1])/32768,'P1',*[round(contrast(actual,f),5) for f in [xx[l],xx[1-l],other]],flush=True)
            for arm,mask in [('iid',np.zeros_like(xx[l])),('own',xx[l]),('swap',xx[1-l]),('exact',other)]:
                fast=run(s,h,mask)
                slow=run(s,h,~mask) if arm!='iid' else fast
                print(arm,fast,slow,'Δ',slow[0]-fast[0],round(fast[2]-slow[2],4),'subtotal',round(cpu()-start,1),flush=True)
if __name__=='__main__':
    import sys
    pilot(*map(int,sys.argv[1:]))
