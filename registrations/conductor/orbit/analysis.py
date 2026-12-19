"""Pointwise paired intervals on independent common Gaussian blocks."""
from pathlib import Path
import numpy as np

from trial import CAL, FIRST, ROOT, model, pulse, RULES


def freq():
    n = CAL-FIRST
    draws = np.random.default_rng(882533).integers(n, size=(20000,n))
    counts=np.zeros((len(draws)+1,n))
    counts[0]=1
    np.add.at(counts[1:], (np.arange(len(draws))[:,None], draws), 1)
    return counts


def f1(v):
    return 2*v[:, -1]/(v[:, -2]+v[:, -3])


def score(rows):
    checks = []
    counts = freq()
    networks=list(model.NAMES)
    def calc(key, index=None, ids=networks):
        x=np.sum([rows[id][key] for id in ids],0)
        return counts @ (x if index is None else x[:,index])
    def qr(t):
        return np.round(np.r_[t[0],np.quantile(t[1:],[.025,.975])],6)
    def test(name,v,lo=-np.inf,hi=np.inf):
        a,b=np.quantile(v[1:],[.025,.975])
        ok=lo<a and b<hi
        checks.append(ok)
        print('PASS' if ok else 'MISS',name,*np.round([v[0],a,b],7),lo,hi)
    def choice(rule='pulse',ids=networks,wrong=False):
        x=calc('replace/'+rule,ids=ids)
        return x[:,4]/x[:,3] if wrong else x[:,2]/x[:,0]
    print('values by network, counts or fractions, PCG64 blocks',FIRST,'through', CAL-1)
    for name in networks:
        w = model.load(name)
        gamma, h = pulse(w)
        c = np.mean((gamma-1)**2,1).argmin()
        print(name,'site',c,'gamma',gamma[c].round(6))
        ref=rows[name]['replace/pulse'].sum(0)
        print('baseline',int(ref[0]-ref[3]),'of',int(ref[0]))
        print('rule, actual accuracy, same chosen, same given mistake, threshold RMSE')
        for k in [*RULES,'last','group']:
            q=rows[name]['replace/'+k].sum(0)
            print(k,' '.join(f'{a:.6f}' for a in (q[1]/q[0], q[2]/q[0],q[4]/q[3])),
                  f"{np.sqrt(rows[name]['error/'+k][:,-1].sum()/q[0]):.6f}" if k in RULES else '-')
        a,b,v=rows[name]['slope'].sum(0)
        print('measured',np.round(a/b,6))
        print('causal, actual, predicted, same destination, F1, drive SSE, full-prefix F1')
        for k in ('pulse','max','shift','flat','fit','blind'):
            q=calc('causal/'+k,ids=[name])
            print(k,*q[0,2:5].astype(int),*np.round([f1(q[:,2:5])[0],q[0,1]/q[0,0],f1(q)[0]],6))
        for role in (['main','other'] if name=='s4' else ['main']):
            true, pred, err=rows[name][role+'/rank'].sum(0)
            print('target',c if role=='main' else 15,'strongest true, predicted, power captured, relative SSE',true.argmax(),pred.argmax(),true[pred.argmax()]/true.max(),err[pred.argmax()]/true[pred.argmax()])
            for k in (['self','others','strongest','partner'] if name=='s4' else ['self','others','strongest']):
                q=calc(role+'/'+k,0,[name])
                print(k,'RMS', round(np.sqrt(q[0,0]/ref[0]),6),'changes',int(q[0,3]),'F1',qr(f1(q)))
    print('A')
    for name,bound in zip(networks,[.97,.80,.94,.97,.50,.88]):
        test('match '+name,choice(ids=[name]),bound,.67 if name=='s3' else np.inf)
    test('match',choice(),.86)
    test('wrong example',choice(ids=['example'],wrong=True),.80)
    test('wrong',choice(wrong=True),.67)
    for name in ('example','s0','s3','s4'):
        test('gain over M '+name,choice(ids=[name])-choice('max',[name]),.018 if name=='example' else .10)
    for k in ('max','flat','shift','parity'):
        test('gain over '+k,choice()-choice(k),.012 if k=='parity' else .06)
    test('disagreement over top2',(1-choice())/(1-choice('top2')),hi=.90)
    for k,limit in [('max',.27), ('parity',.65)]:
        test('threshold SSE vs '+k,calc('error/pulse',-1)/calc('error/'+k,-1),hi=limit)
    for k in RULES:
        print('pooled',k,'agreement',qr(choice(k)),'on errors',qr(choice(k,wrong=True)),'gain over',qr(choice()-choice(k)))
    print('B')
    u=calc('causal/pulse')
    for k,limit in [('max',.38),('flat',.60)]:
        test('delta SSE vs '+k,u[:,1]/calc('causal/'+k,1),hi=limit)
    test('F1',f1(u[:,2:5]),.72)
    for name in ('example','s4'):
        test('F1 '+name,f1(calc('causal/pulse',ids=[name])[:,2:5]),.8)
    test('F1 gain vs max',f1(u[:,2:5])-f1(calc('causal/max')[:,2:5]),.06)
    test('F1 full donor',f1(u),hi=.45)
    for k in ('pulse','max','shift','flat','fit','blind'):
        v=calc('causal/'+k)
        print('pooled',k,'tally',v[0,2:].astype(int),'F1',qr(f1(v[:,2:5])),'full',qr(f1(v)))
    print('C')
    for j,role in [(12,'main'),(15,'other')]:
        a,b=[calc(role+'/'+k,0,['s4']) for k in ('partner','self')]
        test('cross/self SSE '+str(j),a[:,0]/b[:,0],3)
        test('cross/self count '+str(j),a[:,3]/b[:,3],1.5)
        test('cross F1 '+str(j),f1(a),.65)
    for q,j in [(1,0),(2,2)]:
        a,b=[calc('main/'+k,q,['example','s1','s2'])[:,0] for k in ('self','others')]
        test('RMS ratio lag '+str(j),np.sqrt(a/b if q==1 else b/a),3)
    print('Registered',sum(checks),'of',len(checks))
    return checks


if __name__=='__main__':
    rows={name:dict(np.load(ROOT/f'test-{name}.npz')) for name in model.NAMES}
    score(rows)
