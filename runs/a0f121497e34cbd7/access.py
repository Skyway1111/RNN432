"""Can any amplitude of the recipient's final gate reproduce a given native decision?"""
from report import *
from interval import intervals

AR = ('D','zD','J','K')
GROUPS = ('all','native_wrong','native_right','lost_error','retained_error','became_right','both_wrong_different')
COLUMNS = ('count','kept','c','off','last','exact','marginal','exactPossible','marginalPossible',
           'exactOnly','marginalOnly','either','neither','correct','correctExact')


def history(w,x,c):
    a,r,o = w
    h,_ = field.states(w,x)
    levels = h[:-1]@(-r[c]/a[c])
    return levels,h[-1],(h[-1]@o.T).argmax(1)


def forced(w,x,c,values):
    a,r,o = w
    h = np.zeros((len(x),16))
    for v,q in zip(x.T,values,strict=True):
        h = (h@r.T+v[:,None]*a).clip(0)
        h[:,c] = q.clip(0)
    return h,(h@o.T).argmax(1)


def can(h,o,c,target,check):
    b = h.copy()
    b[:,c] = 0
    logit = b@o.T
    lo,hi = intervals(logit,o[:,c],target)
    good = hi>=lo
    assert (good|~check).all()
    # Verify by directly installing an interior point in every nondegenerate interval.
    safe = good & (hi>lo+1e-7)
    trial = np.where(np.isinf(hi),lo+1,(hi+lo)/2)
    guess = (logit[safe]+trial[safe,None]*o[:,c]).argmax(1)
    if (guess!=target[safe]).any():
        top = logit[safe]+trial[safe,None]*o[:,c]
        gap = top.max(1)-top[np.arange(len(top)),target[safe]]
        assert gap.max()<1e-7
    return good


def test(w,x,ix,native,y,ref=None):
    c,_,_,other = ix
    a,r,o = w
    levels,_,base = native
    tau,old,pred = history(w,x,c)
    now = a[c]*(x.T-tau)
    val = a[c]*(x.T-levels)
    order = np.argsort(now,axis=1,kind='stable')
    marginal = np.empty_like(now)
    np.put_along_axis(marginal,order,np.sort(val,axis=1),axis=1)
    exact,ans = forced(w,x,c,val)
    sorted_h,guess = forced(w,x,c,marginal)
    last = old.copy()
    last[:,c] = val[-1].clip(0)
    final = (last@o.T).argmax(1)
    wrong = base!=y
    keep = pred==base
    actual = ans==base
    sham = guess==base
    if ref is not None:
        for key,out,drive in [('native',ans,val),('marginal',guess,marginal)]:
            count = np.r_[choices(pred,base,out,y),(drive>0).sum(),np.sum((drive>0)!=(val>0)),
                          (val>0).sum(),(now>0).sum(),np.sum((now>0)!=(val>0)),
                          np.sum((out==base)&wrong),wrong.sum()]
            np.testing.assert_array_equal(count,ref[key],err_msg=key)
    before = can(old,o,c,base,keep)
    assert ((final!=base)|before).all()
    after = can(exact,o,c,base,actual)
    matched = can(sorted_h,o,c,base,sham)
    off = can(old,o,other,base,keep)
    lost = wrong&~keep
    masks = np.stack([np.ones(len(y),bool),wrong,~wrong,lost,wrong&keep,lost&(pred==y),lost&(pred!=y)])
    values = np.stack([np.ones(len(y),bool),keep,before,off,final==base,actual,sham,after,matched,
                       actual&~sham,sham&~actual,actual|sham,~(actual|sham),pred==y,ans==y])
    assert len(masks)==len(GROUPS) and len(values)==len(COLUMNS)
    q = masks.astype(float)@values.T
    return dict(q=q,sign=a[c]>0,role=forecast(w)[0]==c)


def collect(age,mode):
    source = paired_array(age)
    ids = data(HERE/'active.npz')['ids']
    audit = mode in ('audit','repeat','smoke')
    n = 4 if mode=='smoke' else GROUP if mode=='repeat' else COUNT
    if audit:
        z = data(HERE/(f'paired{age}'+('_repeat' if mode=='repeat' else '')+'.npz'))
        arm = list(z['arms'])
    rows = []
    for i in range(n):
        seed = (2176001 if mode=='repeat' else 2170000)+i if audit else [2176992,i]
        x = gaussian(seed,PANEL)
        y = x.argsort(1)[:,-2]
        native = history(unpack(source['N'][i]),x,ids[i,0])
        out = []
        for name in AR:
            ref = {k:z['rescue/'+k][i,arm.index(name)] for k in ('native','marginal')} if audit else None
            out.append(test(unpack(source[name][i]),x,ids[i],native,y,ref))
        rows.append(stack(out))
        if (i+1)%64==0:
            print('through',i,'CPU',round(process_time(),2))
    if audit:
        print('All P3F choices, exact errors and opening counts match',age,n,len(AR),'arms',mode)
    if mode=='fresh':
        save('access'+str(age),rows,age=age,arms=np.array(AR),fields=np.array(COLUMNS),groups=np.array(GROUPS))
    return stack(rows)


def summarize(z):
    print('Final gate feasibility at',z.get('age','audit'),'starts',len(z['q']))
    print('groups',*GROUPS)
    print('fields after raw count / fractions within group',*COLUMNS[1:])
    for b,name in enumerate(AR):
        q = z['q'][:,b]
        print(name,'n positive and retained c+',z['sign'][:,b].sum(),z['role'][:,b].sum())
        for tag,v in zip(GROUPS,q.sum(0)):
            print(tag,int(v[0]),fmt(*(v[1:]/v[0])))
        lost,wrong,kept = q[:,3],q[:,1],q[:,4]
        show(name+' lost error infeasible after forcing',1-ratio(lost[:,7],lost[:,0]))
        show(name+' lost error infeasible before',1-ratio(lost[:,2],lost[:,0]))
        show(name+' lost error restored by exact',ratio(lost[:,5],lost[:,0]))
        show(name+' lost error feasible but not restored',ratio(lost[:,7]-lost[:,5],lost[:,0]))
        show(name+' retained error lost after exact',1-ratio(kept[:,5],kept[:,0]))
        show(name+' same N wrong exact minus marginal',ratio(wrong[:,9]-wrong[:,10],wrong[:,0]))
        show(name+' discordant N wrong outcomes',ratio(wrong[:,9]+wrong[:,10],wrong[:,0]))


if __name__=='__main__':
    if sys.argv[1]=='report':
        for path in sorted(HERE.glob('access*.npz')):
            summarize(data(path))
    else:
        z = collect(int(sys.argv[1]),sys.argv[2])
        if sys.argv[2]=='fresh':
            summarize(z)
