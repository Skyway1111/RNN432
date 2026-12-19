"""Audit sign creation, continuous inhibition and receiver selection separately."""
from study import *
from score import ARMS,AFTER
from features import path
from landmark import basis


def edges(w,sites):
    q = np.arange(len(w))[:,None]
    a = w[:,:16]
    i,j = sites[:,1:4],sites[:,:1]
    return w[q,16+i*16+j],a[q,i],np.stack([path(v)[r,s] for v,r,s in zip(w,i,j)])


def split(src,dst,ix,panel):
    # Recurrence in one common activation convention, versus input/readout.
    r,g = [],[]
    for w in (src,dst):
        a,b,v = basis(w,panel)
        j,I = ix[0],ix[1:4]
        r.append((-b[I,j]).clip(min=0))
        g.append(v[I]*max(a[j],0)/np.linalg.norm(a*v))
    values = np.log1p(np.linalg.norm(np.array(r)[:,None]*np.array(g),axis=-1))
    total = values[1,1]-values[0,0]
    recurrent = (values[1]-values[0]).mean()
    return [total,recurrent,total-recurrent]


def signs(d):
    ix = d.pred['sites']
    src = d.base.slot('N')
    old,neg,q0 = edges(src,ix)
    p = np.random.default_rng(1711015).normal(size=(256,10))
    print('Signs at frozen 3 sites from 8192. Numbers of pre-edges, not independent starts.')
    print('All, inhibitory, receiver a<0, both, Q8<.1, Q8<.5',old.size,(old<0).sum(),(neg<0).sum(),
          ((old<0)&(neg<0)).sum(),(q0<.1).sum(),(q0<.5).sum())
    print('Rows: rate negative, negative and a_i<0, Q>1. Previously nonnegative→negative, →Q>1, retained negative. Conditional on Q8<.1, Q>1 and negative.')
    for label,q in [('active',d.current),('restored',d.late)]:
        effects = {}
        print(label)
        for a in q.arms:
            w = q.slot(a)
            v,b,g = edges(w,ix)
            np.testing.assert_allclose(np.linalg.norm(g,axis=1),q(a,'q'),atol=1e-12)
            u = v<0
            strong = g>1
            print(a,*np.round([u.mean(),(u&(b<0)).mean(),strong.mean(),u[old>=0].mean(),strong[old>=0].mean(),
                               u[old<0].mean(),strong[q0<.1].mean(),u[q0<.1].mean()],7))
            effects[a] = (u,strong)
            if a in 'NRSCXZ':
                dec = np.array([split(first,last,loc,p) for first,last,loc in zip(src,w,ix)])
                np.testing.assert_allclose(dec[:,0],q(a,'qlog')-d.base('N','qlog'),atol=1.e-10)
                print(a,'log(1+q) gain, recurrence, IO (RMS basis)',*dec.mean(0).round(7),'high',*dec[d.high].mean(0).round(7))
        for ab in ('SR','CS','ZA','NB','BR'):
            for elig,tag in [(old>=0,'R8>=0'),(q0<.1,'Q8<.1')]:
                for k,metric in enumerate(('negative','Q>1')):
                    delta = effects[ab[0]][k].astype(float)-effects[ab[1]][k]
                    d.boot.fraction(ab+' '+tag+' '+metric,(delta*elig).sum(1),elig.sum(1))


def credit(d):
    from near import DIRECT
    values = d.pred['immediate']
    rec,non,small = (values[:,DIRECT.index(k),2] for k in ('NR','NC','ZA'))
    np.testing.assert_allclose(rec,d.pred['opportunity'][:,:,11],atol=1.e-12)
    print('Direct CE use contributions on one independent panel 1711010. Positive favors inhibition.')
    for label,b,ids in [('all',d.boot,d.all),('high',d.sub,d.high),('matched',d.sub,d.match)]:
        r,c,s = rec[ids],non[ids],small[ids]
        data = {'record':r,'nonrecord':c,'total':r+c,'small':(r+s)/2,'large':(r-s)/2,
                'record positive':r>0,'nonrecord negative':c<0,'both':(r>0)&(c<0)}
        b.rows({label+' '+k:v.mean(1) for k,v in data.items()})


def timing(d):
    for title,z,b,ids in [('all',d.current,d.boot,d.all),('high',d.current,d.sub,d.high)]:
        print('Event times',title,'growth contrast S−R. Negative edge proportion, raw inhibition and log strength.')
        for q in (z,d.late):
            for j,t in enumerate(q.times):
                V = q.data['values']
                s,r = [V[ids,q.arms.index(a),j].astype(float) for a in 'SR']
                delta = {str(t)+' negative':((s<0).astype(float)-(r<0)).mean(1),
                         str(t)+' raw':(r-s).mean(1)}
                for name in ('q','A'):
                    delta[f'{t} log1p({name})'] = (np.log1p(q.slope('S',name)[:,j])-np.log1p(q.slope('R',name)[:,j]))[ids]
                b.rows(delta)
        print('High-value contrasts for measured decisions and strength',title)
        fields = ['qlog','Y','V','six','acc','A10']
        for ab in ['SR','NR','VR','UR','ZA','CS','HG','SB','BR']:
            b.rows({ab+' '+name:z.pair(ab,name)[ids] for name in fields})


if __name__=='__main__':
    d = Study()
    credit(d)
    timing(d)
    signs(d)
