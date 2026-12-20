"""Post-selected failure cases. Exact rational classification on the entire last-input line."""
from fractions import Fraction as Q
import sys
from path import repair
from audit import logits
from report import data
from study import *

def exactline(w,x,d):
    a,r,o=unpack(np.array([Q(float(q)) for q in w]),d)
    h=np.zeros(d,dtype=object)
    for t in x: h=np.maximum(r@h+a*Q(float(t)),0)
    b=r@h
    knots=sorted(set(-u/v for u,v in zip(b,a) if v))
    edges=[-np.inf,*knots,np.inf]
    spans=[]
    for lo,hi in zip(edges,edges[1:]):
        z=hi-1 if lo==-np.inf else lo+1 if hi==np.inf else (lo+hi)/2
        on=(a*z+b)>0
        m,v=o@(a*on),o@(b*on)
        for i in range(len(m)):
            l,u=lo,hi
            for j in range(len(m)):
                f,k=m[i]-m[j],v[i]-v[j]
                if f>0: l=max(l,-k/f)
                elif f<0: u=min(u,-k/f)
                elif k<0 or (k==0 and j<i): u=l
                if u<=l: break
            if l<u: spans.append((l,u,i))
    spans.sort()
    assert spans[0][0]==-np.inf and spans[-1][1]==np.inf
    assert all(u==v for (_,u,_),(v,_,_) in zip(spans,spans[1:]))
    merged=[]
    for l,u,i in spans:
        if merged and merged[-1][2]==i: merged[-1]=(merged[-1][0],u,i)
        else: merged.append((l,u,i))
    return [(float(l),float(u),i) for l,u,i in merged]

def describe(p,r,x):
    return logits(r[0],r[1][0],np.array([x]),p.d)[0]

def diagnose(p,step,x,new,lost):
    d=p.d
    da,dr,do=unpack(step,d)
    a,r,o=unpack(p.w+step,d)
    h=np.zeros(d)
    dh=hp=h
    on=[]; err=[]; approx=[]; predicted=[]
    for t in p.x[0]:
        z=p.r@h+p.a*t
        dz=p.r@dh+dr@h+da*t
        zp=r@hp+a*t
        A=z>0
        on.append(A)
        err.append([np.maximum(zp,0)-A*zp,A*(dr@dh)])
        approx.append([np.maximum(z+dz,0)-A*(z+dz),A*(dr@dh)])
        predicted.append((z,dz,zp))
        h,dh,hp=np.maximum(z,0),A*dz,np.maximum(zp,0)
    linear=p.r@(h+dh)+dr@h+a*x
    true=r@hp+a*x
    sec=np.divide(np.maximum(true,0)-np.maximum(linear,0),true-linear,
                  out=(true>0).astype(float),where=true!=linear)
    c=(o[new]-o[lost])*sec
    toll=[c@(dr@dh)]
    behind=[]; warning=[]
    for j in reversed(range(len(on))):
        c=c@r
        behind.append(np.stack(err[j])*c)
        c=c*on[j]
    exact=np.stack(behind[::-1])
    delta=(o[new]-o[lost])@(np.maximum(true,0)-np.maximum(linear,0))
    np.testing.assert_allclose(delta,sum(toll)+exact.sum(),atol=1.e-11)
    approx=np.stack(approx)
    c=(o[new]-o[lost])*(linear>0)
    for j in reversed(range(len(on))):
        c=c@p.r
        warning.append(approx[j]*c)
        c=c*on[j]
    hat=np.stack(warning[::-1])
    ix=np.unravel_index(np.argmax(abs(exact)),exact.shape)
    t,kind,u=ix
    print('actual-vs-L margin residual',delta,'gate causes',exact[:,0].sum(),
          'cross products',sum(toll)+exact[:,1].sum(),'largest source earlier time,kind(0 jump 1 cross),unit',tuple(map(int,ix)))
    print('dominant exact / predicted contribution',exact[ix],hat[ix],
          'old preact, tangent delta, actual preact',*[g[u] for g in predicted[t]])
    e=np.zeros(d)
    for j in range(len(on)):
        e=on[j]*(p.r@e)
        if j==t: e[u]+=approx[ix]
    y=o@np.maximum(linear+p.r@e,0)
    print('winner correcting this source alone using predicted impulse',y.argmax(),'post corrected margin',y[new]-y[lost])

def testcases(g):
    z=data(g,'live')
    f=data(g,'forecast')
    d,n=sz(g)
    candidates={}
    for i in range(len(z['ids'])):
        vals=z['witness'][i]
        xx=draw(g,i,3,z['config'][3])
        w=raw(g)[0][i,0].astype(float)
        step=z['delta'][i]
        for j in np.unique(vals[:,0].astype(int)):
            p=Prefix(w,xx[j:j+1],d)
            actual,changed=p.full(step)
            l=p.linear(step)
            models=[p.base,actual,l,variant(l,3),p.linear(f['steps'][i,0]),*repair(p,step)]
            curves=[p.inspect(m,0) for m in models]
            t=np.unique(np.r_[-10.,np.concatenate([c[:,0] for c in curves]),p.labels[0,2:4]])
            probe=(t[:-1]+t[1:])/2
            mass=ndtr(t[1:])-ndtr(t[:-1])
            i0,i1,i2,i3,i4,i5,i6=np.stack([c[np.searchsorted(c[:,0],probe),1].astype(int) for c in curves])
            before=logits(p.base[0],p.b[0],probe,d)
            rank=np.sum(before>before[np.arange(len(probe)),i1,None],axis=1)+1
            s,m=p.labels[0,2:4]
            y=np.where(probe>m,int(p.labels[0,0]),np.where(probe<s,int(p.labels[0,1]),n-1))
            outside=~np.isin(i1,[*p.labels[0,:2],n-1])
            absent=~np.isin(i1,curves[0][:,1])
            same=np.all((p.b+probe[:,None]*p.a>0)==(actual[1]+probe[:,None]*actual[0][:d]>0),axis=1)
            masks={
                'old-boundary':(i1!=i0)&(rank>=3)&absent&outside&(i1==i2)&(i1!=i3)&(i1==i4)&
                                  (y!=i0)&(y!=i1)&same&(~changed[0]),
                'prefix-jump':(i1!=i0)&(i1!=i2)&(i1==i6)&(i1==i5)&changed[0],
                'future-batch':(i1!=i0)&(i2==i1)&(i4!=i1)&(y==i1)}
            for tag,mask in masks.items():
                if not mask.any(): continue
                k=np.argmax(mask*mass)
                if tag not in candidates or candidates[tag][0]<mass[k]:
                    candidates[tag]=(mass[k],i,j,t[k],t[k+1],probe[k],y[k],rank[k],step,p,models,curves)
    assert len(candidates)==3
    for tag,(prob,i,j,lo,hi,x,y,rank,step,p,models,curves) in candidates.items():
        print('\nPOST-SELECTED',tag,'start',z['ids'][i],'key',key(g,i,3),'row',j,'prefix',p.x[0].tolist())
        print('constant decisions x in',lo,hi,'mass',prob,'mid',x,'label',y,'rank of new winner at midpoint before',rank)
        lines=[]
        for dz in (np.zeros_like(step),step):
            line=exactline(p.w+dz,p.x[0],d)
            lines.append(line)
            print('exact dyadic intervals, boundaries rounded',line)
        labels=[]
        for name,q,c in zip(('old','post','L','cap','exante','jump','jump2'),models,curves):
            choice=int(c[np.searchsorted(c[:,0],x),1])
            labels.append(choice)
            if name=='cap': print(name,choice);continue
            v=describe(p,q,x)
            assert choice==v.argmax()
            pair=v.argsort()[-1:-4:-1]
            print(name,choice,'top slots/scores',list(zip(pair.tolist(),v[pair].tolist())))
        for choice,line in zip(labels[0:2],lines):
            assert any(l-1.e-11<=lo<hi<=u+1.e-11 and v==choice for l,u,v in line)
        if tag=='old-boundary':
            assert labels[1] not in [k for l,u,k in lines[0]]
            print('unchanged prefix and midpoint last gates. New winner absent on full old real line, both answers wrong.')
            if lo<0<hi:
                exact=[p.base,models[1],models[2],models[4]]
                same=np.array_equal(p.b>0,models[1][1]>0)
                print('probe x=0 earlier rank order',np.argsort(-describe(p,p.base,0)).tolist(),
                      'unchanged last gates',same,'old/post/L/exante',
                      [int(describe(p,s,0).argmax()) for s in exact])
                print('x=0 interpolated winner on grid 0:.1:1',
                      [int(describe(p,p.full(t*step)[0],0).argmax()) for t in np.linspace(0,1,11)])
        if tag=='prefix-jump': diagnose(p,step,x,labels[1],labels[2])
        if tag=='future-batch':
            print('independent sibling winner',describe(p,p.full(z['sib'][i])[0],x).argmax())
        path=[]
        for t in np.linspace(0,1,101):
            top=describe(p,p.full(t*step)[0],x).argmax()
            if not path or top!=path[-1][1]: path.append((float(t),int(top)))
        print('first observations of successive winners along actual displacement, 0.01 grid',path)
    ii=int(np.argmax(z['witness'][:,7,1]))
    j=int(z['witness'][ii,7,0])
    p=Prefix(raw(g)[0][ii,0].astype(float),draw(g,ii,3,z['config'][3])[j:j+1],d)
    dz=z['delta'][ii]
    print('\nLargest prefix G tangent error',z['ids'][ii],key(g,ii,3),j,'prefix',p.x[0].tolist())
    models=[p.base,p.full(dz)[0],variant(p.linear(dz),3),p.linear(dz)]
    a,b=p.sweep(models)
    print('raw G derivative',b[1,0,:4].sum(),'true, capped, L',a[:,0,0])
    base=p.inspect(p.base,0)
    for (c,old),(_,new) in zip(base,base[1:]):
        i,k=int(old),int(new)
        h=p.b[0]+c*p.a
        da,dr,do=unpack(dz,d)
        slope=((p.o[k]-p.o[i])*(h>0))@p.a
        dif=(p.o[i]-p.o[k])@( (h>0)*(models[-1][1][0]-p.b[0]+c*da) )+(do[i]-do[k])@h.clip(min=0)
        print('old edge',c,i,k,'right-minus-left slope',slope,'left-minus-right dz',dif,'dx',dif/slope if slope else 'singular')

if __name__=='__main__': testcases(0)
