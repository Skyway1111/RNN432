"""Attribution on a single A/M/V/B step. Projected and hard labels see the same inputs."""
import sys
import numpy as np

from forecast import gradient
from pack import gather,load
from experiments.reversal import advance,cases
from score import unpack
from report import Results
from spec import CACHE,FIRST,HERE,INDEX,RATES,TEST
from train import reference

BANK = [slice(0,16),slice(16,272),slice(272,416),slice(416,432)]
SOURCES = ['oracle','scalar','block','mean','variance','total','fixed','direct','norm','none']


def residual(w,x):
    w = w.astype(float)
    y = np.eye(10)[x.argsort(1)[:,-2]]
    adjoint = y-reference(x)
    hard,d = [],[]
    for xx,dd in zip(x.reshape(-1,1024,10),adjoint.reshape(-1,1024,10),strict=True):
        hard.append(gradient(w,xx))
        d.append(gradient(w,xx,dd))
    hard,d = np.stack(hard),np.stack(d)
    qdiff = np.mean(hard**2-(hard+d)**2,0)
    cross = -2*((hard+d)*d).mean(0)
    np.testing.assert_allclose(qdiff,cross+(d*d).mean(0),rtol=1e-10,atol=1e-15)
    return np.stack([d.mean(0),d.var(0,ddof=1),cross])


def simulate(data,rows,blind=False):
    w,tm,tv = data['src'][:,:3].astype(float).transpose(1,0,2)
    d,g,q = data['forces'].transpose(1,0,2)
    if blind:
        gm,gv = tm-d,tv
    else:
        gm,gv = data['src'][:,3:5].astype(float).transpose(1,0,2)
    sample,var,cross = rows.transpose(1,0,2)
    block = np.zeros_like(tv)
    for j in BANK:
        block[:,j] = tv[:,j]*gv[:,j].sum(1,keepdims=True)/tv[:,j].sum(1,keepdims=True)
    ratio = gv.sum(1,keepdims=True)/tv.sum(1,keepdims=True)
    approx = [gv,tv*ratio,block,tv+d*d,tv+var,tv+d*d+var,
              np.maximum(tv+sample**2+var*(63/64)+cross,0),q]
    def step(m,v):
        return -float(RATES['C'][0])*(.001*w+(.9*m+.1*g)/(np.sqrt(.999*v+.001*q)+1e-8))
    delta = step(gm,tv)
    impact = np.stack([delta-step(gm,v) for v in approx],1)
    length_effect = np.zeros_like(delta)
    if not blind:
        norms = data['log'][:,[INDEX[a,1] for a in ('BC','MC')],3]
        length_effect = (1-norms[:,0]/norms[:,1])[:,None]*delta
    impact = np.concatenate([impact,length_effect[:,None],np.zeros_like(delta[:,None])],axis=1)
    components = np.stack([(impact[:,:,j]*d[:,None,j]).sum(2) for j in BANK],2)
    lead = step(gm,tv)-step(tm,tv)
    lead_components = np.stack([(lead[:,j]*d[:,j]).sum(1) for j in BANK],1)
    return components,lead_components


def contrast(flat,q):
    w = unpack(flat)
    h = advance(w,np.zeros((*q.prefix.shape[:2],16)),q.prefix)
    end = np.maximum((h@w.Wh.T)[:,None]+q.suffix[None]*w.Wi,0)
    coeff = q.mass.prod(0)/(2*q.mass.sum(0))
    diff = end[0]-end[1]
    readout = w.Wo[q.target[0,0]]-w.Wo[q.target[0,1]]
    return coeff@np.einsum('ni,ni->n',diff[0]-diff[1],readout)/len(coeff)


def replacements(w,panels):
    left = w[INDEX['MC',1]]
    right = [w[INDEX[a,1]] for a in ('AC','BC')]
    out = np.empty((2,2,4,2))
    for j,q in enumerate(panels):
        full = contrast(left,q)
        for i,base in enumerate(right):
            none = contrast(base,q)
            for k,bank in enumerate(BANK):
                a,b = base.copy(),left.copy()
                a[bank] = left[bank]
                b[bank] = base[bank]
                out[j,i,k] = contrast(a,q)-none,full-contrast(b,q)
    return out


def generate(data):
    x = np.random.default_rng(TEST+11).normal(size=(65536,10))
    panels = [cases(9,1,TEST+i,8192) for i in (0,1)]
    rows,banks = [],[]
    for i,seed in enumerate(data['seeds']):
        rows.append(residual(data['src'][i,0],x))
        banks.append(replacements(data['w'][i],panels))
        if i%8==7 or i+1==len(data['seeds']):
            print('Integrated squared gradients and replaced banks through',seed)
    return np.stack(rows),np.stack(banks)


def report(data,rows,banks):
    stats = Results(data)
    truth = stats.delta('MC','BC',1,'Dloss')
    effect = stats.delta('MC','AC',1,'Dloss')
    components,lead = simulate(data,rows)
    pred = components.sum(2)
    no_history,no_lead = simulate(dict(src=data['src'][:,:3],forces=data['forces']),rows,True)
    blind = no_history[:,SOURCES.index('total')].sum(1)
    print('m and v responses at +1, Dloss. Banks Wi Wh old-O last-O')
    print('M-A forecast contributions',lead.mean(0),'without shadow',no_lead.mean(0))
    print('M-B true mean, rms',truth.mean(),np.mean(truth**2)**.5)
    print('v model mean rmse bias sign agreement, predicted bank contributions')
    for k,name in enumerate(SOURCES):
        f = pred[:,k]
        print(name,f.mean(),np.mean((f-truth)**2)**.5,(f-truth).mean(),np.mean(f*truth>0),*components[:,k].mean(0))
    print('last output max abs teacher diff m and v',abs(data['src'][:,1:3,416:]-data['src'][:,3:5,416:]).max((0,2)))
    for a,b in [('MC','BC'),('mC','bC'),('vC','AC')]:
        stats.test(a,b,1,'Dloss')
    total = pred[:,SOURCES.index('total')]
    actual_scale = (1-stats.log('BC',1,'path')/stats.log('MC',1,'path'))*(stats.value('MC',1,'Dloss')-stats.value('T',0,'Dloss'))
    print('Requirement for 25% lower MSE, +1 M-B. Last columns use strictly ex-post controls.')
    controls = {name:pred[:,SOURCES.index(name)] for name in ('none','mean','variance','scalar','block','fixed','direct','norm')}
    controls['actual_length_and_change'] = actual_scale
    for name,ref in controls.items():
        gain = .75*(ref-truth)**2-(total-truth)**2
        stats.show('0.75 MSE base - total '+name,gain,'>')
        stats.mse_ratio('total vs '+name,truth,total,ref)
    stats.mse_ratio('blind M-B vs zero',truth,blind,0.)
    stats.mse_ratio('blind M-A vs zero',effect,no_lead.sum(1),0.)
    stats.show('blind sign positive',(blind>0).astype(float),'>',.8)
    stats.show('true sign positive',(truth>0).astype(float),'>',.8)
    stats.show('blind sign correct',(blind*truth>0).astype(float),'>',.8)
    stats.show('0.50 MSE zero - blind',.5*truth**2-(blind-truth)**2,'>')
    for name,y,out in [('M-B',truth,blind),('M-A',effect,no_lead.sum(1))]:
        print('without donor m or v',name,'mean forecast, RMSE, fraction same sign',
              out.mean(),np.mean((out-y)**2)**.5,np.mean(y*out>0))
        stats.show('blind minus truth '+name,out-y)
    measurements = banks.mean((1,4))
    shares = []
    for j,(name,y,estimate) in enumerate([('M-A',effect,lead),('M-B',truth,components[:,5])]):
        raw = measurements[:,j]
        print(name,'raw effect',y.mean(),'bank sums',raw.sum(1).mean(),'mean by bank',raw.mean(0))
        print('bank prediction RMSE',np.sqrt(((raw-estimate)**2).mean(0)))
        print('last-row largest intervention',np.max(abs(banks[:,:,j,-1])))
        denom = stats.counts@y
        print('nonpositive bootstrap denominators',np.sum(denom<=0))
        assert np.all(denom>0)
        share = raw[:,1].mean()/y.mean()
        boot = (stats.counts@raw[:,1])/denom
        shares.append((share,boot))
        stats.emit('Wh share '+name,share,boot,*[('>',.40),('<',.35)][j])
    stats.emit('Wh share gap m-v',shares[0][0]-shares[1][0],shares[0][1]-shares[1][1],'>',.15)


def select(data,idx):
    return {k:data[k][idx] for k in ('seeds','w','src','forces','log','score')}


if __name__=='__main__':
    mode = sys.argv[1]
    data = gather(10) if mode=='dev' else load()
    if mode in ('dev','prepare','audit'):
        rows,banks = generate(data)
        if mode=='prepare':
            np.savez_compressed(HERE/'residual.npz',rows=rows,banks=banks)
        if mode=='audit':
            with np.load(HERE/'residual.npz') as saved:
                np.testing.assert_allclose(rows,saved['rows'],atol=1e-12,rtol=1e-12)
                np.testing.assert_allclose(banks,saved['banks'],atol=1e-12,rtol=1e-12)
            print('All residual forecasts and bank interventions verified')
    else:
        assert mode=='report'
        with np.load(HERE/'residual.npz') as saved:
            rows,banks = saved['rows'],saved['banks']
    for label,idx in [('development',slice(None,10)),('held out',slice(10,None))]:
        if mode=='dev' and label=='held out':
            continue
        print(label,'supplemental moment tests',len(rows[idx]))
        report(select(data,idx),rows[idx],banks[idx])
