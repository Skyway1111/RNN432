"""Exact angular decisions before and after representation-preserving edits."""
from metrics import *
from paths import *
from late import LAST

def oriented_both(w):
    a,b,c,k,l,j,d,e=w.T
    return (a<0)&(b>0)&(d>0)&(e<0)

def family(w):
    a,b,c,k,l,j,d,e=w.T
    beta=-b*e
    alpha=-a*d
    theta=-a*c/b
    delta=-j*b/a
    minus=(beta*theta-alpha*l)/(alpha+beta)
    plus=(alpha*delta-beta*k)/(alpha+beta)
    return np.column_stack([theta,delta,alpha/(alpha+beta),l+theta,delta+k,minus,plus])

def edit(w):
    zero=w.copy()
    zero[:,L]=0.
    fix=zero.copy()
    sham=zero.copy()
    delta=w[:,D]*w[:,L]/w[:,E]
    fix[:,C]+=delta
    sham[:,C]-=delta
    return zero,fix,sham

def endpoints(base,z):
    panel=Panel(np.repeat(z['seed'],2))
    p=np.repeat(base['p'][base['take']],2)
    h=z['clock'].reshape(-1,len(CLOCK))
    w=z['w'][:,:,6,:].reshape(-1,8)
    signs=oriented_both(w)
    reg=decisions(w,p)
    assert np.array_equal(reg[:,0],h[:,7])
    print('\nP5 H=16384 after first entrance. True strict sign support and angular decisions. S',len(w))
    print('score fields',SCORE,'transition (from baseline)',CHANGE)
    print('endpoint mean',reg.mean(0))
    minority('H',panel,reg)
    print('H both, bilateral orientation, orientation exceptions',int(reg[:,0].sum()),signs.sum(),int(np.sum(reg[:,0]!=signs)))
    left=signs&(h[:,0]==1)
    right=signs&(h[:,0]==2)
    delta=panel.meddiff('L medians, L-first minus D-first',w[:,L],left,right)
    bound('P5 median L separation',delta,'>',3.)
    for code,name,valid in [(1,'L-first',left),(2,'D-first',right)]:
        allroute=h[:,0]==code
        print(name,'all mean including other signs',reg[allroute].mean(0))
        if not valid.any():
            continue
        wc=w[valid]
        print(name,'end bilateral A<0<B,D>0>E',len(wc))
        print('weight p10 p50 p90',np.quantile(wc,[.1,.5,.9],axis=0))
        print('θ,δ, α weight share, overlap−, overlap+, threshold−, threshold+ p10 p50 p90')
        fac=family(wc)
        print(np.quantile(fac,[.1,.5,.9],axis=0))
        bound('P5 '+name+' negative overlap',Panel(panel.group[valid]).value('overlap',fac[:,3]>0),'>',.90)
        for k in (1,2):
            val=panel.value(name+' '+SCORE[k],reg[:,k],valid)
            bound('P5 '+name+' '+SCORE[k],val,'>',.97)
    # A positive width is essential for using a single affine boundary.
    x=w[signs]
    pole=p[signs]
    sub=Panel(panel.group[signs])
    flag=h[signs,0]
    z0,fix,sham=edit(x)
    overlap=family(x)[:,3]>0
    both=overlap&(family(fix)[:,3]>0)
    print('strict compensation n, overlap before and after',len(x),both.sum())
    flips=[]
    for name,new in [('L=0',z0),('compensated',fix),('opposite C',sham)]:
        changes=compare(x,new,pole)
        flips.append(changes[:,0])
        nw=decisions(new,pole)
        print(name,'all signed shifts in scores, changes',nw.mean(0)-reg[signs].mean(0),changes.mean(0))
        for r in (1,2):
            ok=flag==r
            if ok.any():
                print(name,'route',r,'angular changes',changes[ok].mean(0))
                sub.value(name+' strict reversals route '+str(r),changes[:,0],ok)
                sub.value(name+' accuracy delta rule0 route '+str(r),nw[:,1]-reg[signs,1],ok)
        if name=='compensated':
            print('max disagreement under either tie rule on double overlap and number outside overlap',
                  changes[both][:,[3,6]].max(initial=0.),(~both).sum())
            if both.any():
                bound('P5 equivalent boundaries max disagreement',changes[both][:,[3,6]].max(),'<',1e-8)
        if name=='opposite C':
            val=sub.value('L-first sham expected strict disagreement',changes[:,0],both&(flag==1))
            bound('P5 sham strict disagreement',val,'>',.01)
    val=sub.contrast('remove L strict disagreement L-first minus D-first',flips[0],flag==1,flag==2)
    bound('P5 self ablation contrast',val,'>',.005)
    # Deduce the reversal probability directly from the two threshold angles.
    cut=family(x)[:,5]
    after=family(z0)[:,5]
    keep=overlap&(family(z0)[:,3]>0)
    pred=abs(np.arctan(cut)-np.arctan(after))/(2*np.pi)
    err=abs(pred-flips[0])
    print('threshold-only reversal prediction count, max error where valid, max otherwise',
          keep.sum(),err[keep].max(initial=0),err[~keep].max(initial=0))
    assert err[keep].max(initial=0)<1e-12
    if (~signs).any():
        u=w[~signs].copy()
        u[:,L]=0
        print('remaining H outcomes including all failures, erase L transitions',
              compare(w[~signs],u,p[~signs]).mean(0))

def persistence(base,z,blind,long,control):
    print('\nP6 extension to',LAST,'age in updates. S',len(long['seed']),'U aligned complement',len(control['seed']))
    i=np.searchsorted(z['seed'],long['seed'])
    np.testing.assert_array_equal(z['seed'][i],long['seed'])
    route=z['clock'][i,:,0].ravel()
    q=Panel(np.repeat(long['seed'],2))
    p=np.repeat(base['p'][np.searchsorted(base['seed'],long['seed'])],2)
    w=z['w'][i,:,6,:].reshape(-1,8)
    u=long['w'].reshape(-1,8)
    yh=decisions(w,p)
    yl=decisions(u,p)
    print('mean scores H and 65536',yh.mean(0),yl.mean(0))
    print('late S any change to strict support along continuation',long['anyChange'].sum())
    q.value('S late Y',yl[:,0])
    minority('late S',q,yl)
    q.value('S gained Y',yl[:,0],yh[:,0]==0)
    val=q.value('S retention',yl[:,0],yh[:,0]==1)
    bound('P6 Y retention',val,'>',.90)
    both=oriented_both(w)&oriented_both(u)
    lr=both&(route==1)
    dr=both&(route==2)
    hgap=q.meddiff('H median L gap on both ages',w[:,L],lr,dr)
    gap=q.meddiff('later median L gap on both ages',u[:,L],lr,dr)
    bound('P6 L gap persists',gap,'>',.50)
    bound('P6 L gap attenuates',gap,'<',hgap)
    for name,mask in [('L',lr),('D',dr)]:
        if mask.any():
            print(name,'both ages n',mask.sum(),'late median weights, geometry, agreement')
            print(np.median(u[mask],0),np.median(family(u[mask]),0),compare(w[mask],u[mask],p[mask]).mean(0))
    inds=np.searchsorted(base['seed'],control['seed'])
    assert np.all(base['u'][inds]&base['aligned'][inds]&~base['take'][inds])
    no=blind['cuts'][inds,0]==0
    new=(control['entered'][:,0]<=LAST)
    print('U aligned complement',len(no),'without prior entry',no.sum(),'new entry',(new&no).sum())
    pop=Panel(control['seed'])
    val=pop.value('U aligned no W entry, obtain first by 65536',new,no)
    bound('P6 new entry among no W entry',val,'>',.50)
    quantiles('age of late reversal among observed',control['entered'][no&new,0])
    print('weak critical visit counts control',control['visits'].sum((0,1)))
    pop.value('later critical weak visit near L*',control['visits'][:,0,3],no)
    pop.value('later critical weak visit between L* and 0',control['visits'][:,0,4],no)
    score=decisions(control['w'][:,0],base['p'][inds])
    pop.value('U aligned no W entry, Y later',score[:,0],no)
    pop.value('Y later among these new entries',score[:,0],no&new)
    pop.value('Y later still no new entry',score[:,0],no&~new)
    print('Aligned nonentrants at W after later entry, D>0, L>1, sustained A<0, sustained D>0',
          (control['sign'][no&new,0]<=LAST).sum(0))
    print('Any bilateral change after W',control['anyChange'].sum())
    from scipy.stats import binomtest
    count=(no&new).sum()
    if count:
        print('95% exact later Y interval given late entry',
              binomtest(int(score[no&new,0].sum()),count).proportion_ci())
        quantiles('late D for late entrants',control['w'][no&new,0,D])
    mask=base['u'][base['take']][i]
    m=np.flatnonzero(np.isin(base['seed'],long['seed'][mask]))
    uu=np.concatenate([u.reshape(-1,2,8)[mask,0],control['w'][:,0]])
    pp=base['p'][np.r_[m,inds]]
    print('U aligned later n, mean',len(uu),decisions(uu,pp).mean(0))

def coverage(base,z,blind,long,control,other):
    from scipy.stats import binomtest
    print('\nP6 late coverage. U at 65536, all aligned and the first',len(other['seed']),'unaligned, by seed order.')
    n=len(blind['seed'])
    # The aligned cohort follows stage 10 after each entry. Its first prefix was all positive.
    use=base['u'][base['take']]
    ids=np.searchsorted(long['seed'],z['seed'][use])
    np.testing.assert_array_equal(long['seed'][ids],z['seed'][use])
    both=np.maximum(z['seenH'][use,0],long['visits'][ids,0])
    def merge(d):
        iv=np.searchsorted(blind['seed'],d['seed'])
        np.testing.assert_array_equal(blind['seed'][iv],d['seed'])
        v=np.maximum(blind['seen'][iv],d['visits'][:,0])
        enter=(blind['cuts'][iv,0]>0)|(d['entered'][:,0]<=LAST)
        y=decisions(d['w'][:,0],base['p'][iv])[:,0]
        return np.column_stack([v[:,:5],enter,y])
    y=decisions(long['w'][ids,0],base['p'][base['u']&base['take']])[:,0]
    align=np.concatenate([np.column_stack([both[:,:5],np.ones(len(both)),y]),merge(control)])
    unalign=merge(other)
    assert len(align)==int((base['u']&base['aligned']).sum())
    print('Endpoint, events/n for aligned, unaligned, standardized estimate and conservative 95% interval')
    def cp(h,total):
        return binomtest(int(h),total).proportion_ci(confidence_level=1-.05/3,method='exact')
    rate=len(align)/n
    mix=cp(len(align),n)
    for i,name in enumerate(('adverse','weak','near STAR','near STAR weak','disputed weak','new A<0','Y at 65536')):
        a,b=[int((v[:,i]>0).sum()) for v in (align,unalign)]
        ca,cb=cp(a,len(align)),cp(b,len(unalign))
        estimate=rate*a/len(align)+(1-rate)*b/len(unalign)
        limits=[q*x+(1-q)*y for q in mix for x in ca for y in cb]
        print(name,a,len(align),b,len(unalign),estimate,min(limits),max(limits))
