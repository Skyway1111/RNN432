"""Predict each response and the changed responses to coupling swaps."""
import numpy as np

from behavior import decision, stat
from common import load


def templates():
    oracle = np.array([1.,-1.,-1.,1.,1.,-1.,0.,0.,-1.,1.])
    result = {0:decision(oracle)[1],2:decision(np.zeros(10))[1]}
    for p in [-1,1]:
        w = np.zeros(10)
        w[0],w[2],w[8] = p,-1,-p
        v,sector = decision(w)
        assert v[0]==p and abs(v[1]-.625)<1.e-12
        result[p] = sector
    m = decision(oracle)[0]
    assert m[0]==0 and abs(m[2]-1)<1.e-12 and m[1]==0.
    return result


def aligned(parts):
    ends = np.unique(np.concatenate([q[0] for q in parts]))
    mass = np.diff(np.r_[0.,ends])
    x = ends-mass/2
    sign,label = np.array([[s[np.searchsorted(a,x)],y[np.searchsorted(a,x)]] for a,s,y in parts]).transpose(1,0,2)
    assert np.max(((label!=label[0])*mass).sum(1))<1.e-12
    return sign,label[0],mass


def quantify(truth,pred):
    value, label, p = aligned([*truth,*pred])
    hard = value>0
    delta = lambda x: (x[0].astype(float)-x[1]).dot(p)
    ans = []
    for u in (value[:2],value[2:]):
        ans.extend([delta((u>0)==label),delta((u!=0)&((u>0)==label))])
    agree = ((hard[:2]==hard[2:])@p).mean()
    exact = ((value[:2]==value[2:])@p).mean()
    actual = hard[0]!=hard[1]
    tagged = hard[2]!=hard[3]
    return np.array([*ans,agree,exact,p@actual,p@tagged,p@(actual&tagged),
                     p@(actual&tagged&(hard[0]==hard[2]))])


def evaluate(f,z):
    maps = templates()
    out = []
    for w,forecast,sign in zip(z['snaps'][:,-1],f['pred'][:,-1],f['grid'][:,-1]):
        actual = [decision(x)[1] for x in w]
        pred = [decision(x)[1] for x in forecast[:4]]
        prior = [maps[v] for v in sign]
        baselines = [pred,prior,[actual[-1]]*4]
        out.append([np.mean([quantify((actual[i],actual[j]),(r[i],r[j]))
                             for i,j in ((0,1),(3,2))],axis=0) for r in baselines])
    q = np.stack(out)
    for name,measure in zip(['polar','predicted support template','actual unforced'],q.swapaxes(0,1)):
        print(name,'true and estimated accuracy/strict gains, hard and three-way agreement, flips, flagged, '
              'overlap, correct-direction overlap',measure.mean(0))
        stat(name+' hard agreement',measure[:,4])
        stat(name+' exact signed agreement',measure[:,5])
        stat(name+' accuracy gain bias',measure[:,2]-measure[:,0])
        stat(name+' strict gain bias',measure[:,3]-measure[:,1])
        if name!='actual unforced':
            stat(name+' changed F1',2*measure[:,8],measure[:,6]+measure[:,7])
            stat(name+' changed recall',measure[:,8],measure[:,6])
            stat(name+' changed precision',measure[:,8],measure[:,7])
    stat('polar vs template hard agreement',q[:,0,4]-q[:,1,4])
    stat('polar vs template signed agreement',q[:,0,5]-q[:,1,5])
    stat('polar vs unforced hard agreement',q[:,0,4]-q[:,2,4])


if __name__=='__main__':
    evaluate(load('forecast'),load('pulse'))
