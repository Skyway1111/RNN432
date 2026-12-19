"""Does withholding Adam steps allow other connections to compensate for a specific missing weight?"""
from report import *


def acute(w,forked,ids,p,arm,trace=False):
    c,j,k,r = ids
    s = dict(J=j,K=k,D=c)[arm]
    a,R,O = w
    z = R.copy()
    z[c,s] = forked.Wh[c,s]
    delta = z[c,s]-R[c,s]
    edited = type(w)(a,z,O)
    sham = R.copy()
    sham[r,r if c==s else s] += delta
    shamw = type(w)(a,sham,O)
    x = p.x
    h = field.states(w,x)[0]
    base = (h[-1]@O.T).argmax(1)
    affected = (forward(edited,x)@O.T).argmax(1)
    trained = (forward(forked,x)@forked.Wo.T).argmax(1)
    other = (forward(shamw,x)@O.T).argmax(1)
    t = h[:-1]@(-R[c]/a[c])
    # If the full recurrent threshold change were known this forcing would be exact.
    g = impulse.pulse(w)[0][c]
    g1 = impulse.pulse(edited)[0][c]
    m = p.lead
    v = m.gap*(g1-g)[m.lag]
    q = np.minimum(m.lag2,8)
    eq = (binary(edited,c)-binary(w,c))[m.lag,q]
    pair = impulse.two_inputs(edited,m,c)-impulse.two_inputs(w,m,c)
    direct = -h[:-1,:,s]*delta/a[c]
    changes = dict(pulse=v,flat=m.gap*(g1-g).mean(),binary=v+m.second*eq,two=pair,openloop=direct)
    counts = {}
    preds = {}
    for name,diff in changes.items():
        pred = impulse.replace(w,x,[c],(t+diff)[...,None]).argmax(1)
        counts[name] = choices(base,affected,pred,p.y)
        preds[name] = pred
    counts['acute_for_training'] = choices(base,trained,affected,p.y)
    counts['sameDose'] = choices(base,affected,other,p.y)
    counts['changed'] = np.r_[len(x),(base==p.y).sum(),(trained==p.y).sum(),(affected==p.y).sum(),
                              (other==p.y).sum(),(base!=trained).sum(),(base!=affected).sum(),(base!=other).sum(),
                              delta,(np.sign(a[c])==np.sign(forked.Wi[c])),s]
    if trace:
        actual = field.states(edited,x)[0]
        oracle = actual[:-1]@(-z[c]/a[c])
        np.testing.assert_array_equal(impulse.replace(w,x,[c],oracle[...,None]).argmax(1),affected)
        preds.update(acute=affected,base=base,forked=trained)
        return counts,preds
    return counts


def summarize(d,primary):
    print('Acute transplant at 65536, N versus N with one held-back weight versus training with that weight held back')
    for name,ix in [('J',0),('K',1),('D',2),('J+K',slice(0,2)),('all',slice(None))]:
        vals = {k:v[:,ix] if isinstance(ix,int) else v[:,ix].sum(1) for k,v in d.items()}
        vv = vals['changed']
        q = vv.sum(0)
        print(name,'raw counts N,Nhit,trainedHit,acuteHit,offHit,trainedChanges,acuteChanges,offChanges',q[:8].astype(int))
        print('rates',fmt(*(q[1:8]/q[0])))
        b = lambda v:v if primary and name in ('D','J+K') else None
        show(name+' accuracy trained less acute',ratio(vv[:,2]-vv[:,3],vv[:,0]),b(.05))
        show(name+' excess changes acute over training',ratio(vv[:,6]-vv[:,5],vv[:,0]),b(.05))
        for k,v in vals.items():
            if k=='changed': continue
            a = v.sum(0)
            print(name,k,'F1 wrongRecall newRecall counts',fmt(2*a[2]/(a[0]+a[1]),a[4]/a[3],a[6]/a[5]),*a[:7].astype(int))
        b = lambda v:v if primary and name=='all' else None
        show(name+' acute F1 two',f1(vals['two']),b(.6))
        show(name+' acute two less one',f1(vals['two'])-f1(vals['pulse']),b(.12))
        show(name+' acute F1 of training-induced changes',f1(vals['acute_for_training']),hi=b(.4))


def run(dev=False,repeat=False):
    if dev:
        z = data(CACHE/'dev.npz')
        w = {a:z['w'][:,l,-1] for l,a in enumerate(ARMS[:4])}
        ids = z['ids']
        n = 2
    else:
        w = paired_array(STOP)
        ids = data(HERE/'active.npz')['ids']
        n = GROUP if repeat else COUNT
    rows = []
    for i in range(n):
        seed = DEV+987+i if dev else (2173000+i if repeat else 2172000+i)
        p = Panel(seed,1024 if dev else PANEL)
        out = []
        for a in ('J','K','D'):
            result = acute(unpack(w['N'][i]),unpack(w[a][i]),ids[i],p,a,True)
            out.append(result[0])
        rows.append(stack(out))
        if (i+1)%32==0:
            print('through',i,'CPU',round(process_time(),3))
    if not dev:
        save('acute'+('_repeat' if repeat else ''),rows)
    summarize(stack(rows),not dev and not repeat)


if __name__=='__main__':
    if 'report' in sys.argv:
        summarize(data(HERE/'acute.npz'),True)
        summarize(data(HERE/'acute_repeat.npz'),False)
    else:
        run('dev' in sys.argv,'repeat' in sys.argv)
