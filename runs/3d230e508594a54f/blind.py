"""No observed intervention signs in the selection rule. Use fixed positive placeholders."""
import numpy as np
from common import load, take, supports
from experiment import forecast_batches, SIZE, WARM, integrate, initial, CONTRAST


def signs_hidden(meta):
    z = dict(meta,sign=np.ones_like(meta['sign']))
    path,_ = integrate(*initial(z,SIZE),WARM,8)
    y = supports(path[:,:,-1])
    return dict(seed=z['seed'],terminal=path[:,:,-1],side=y,delta=(y==0)@CONTRAST)


def report(f,z,b):
    from behavior import stat
    np.testing.assert_array_equal(f['seed'],b['seed'])
    observed = z['grid'][:,-1]
    d = (observed==0)@CONTRAST
    marked = b['delta']!=0
    print('Fixed-sign forecast n, signed counts, overlap, incidence by sampled sign pair')
    print(len(d),np.unique(b['delta'],return_counts=True),np.mean(b['delta']==f['delta']))
    print(np.unique(f['sign'],axis=0,return_counts=True))
    for k in (f['delta']!=0,marked):
        print('subset',k.sum(),np.unique(f['sign'][k],axis=0,return_counts=True)[1])
    stat('fixed-sign forecast signed support',(b['side']==observed).mean(1))
    stat('fixed-sign marked directional gain',np.sign(b['delta'][marked])*d[marked])
    stat('fixed-sign forecast MSE gain vs zero',d**2-(b['delta']-d)**2)
    stat('prestate-only policy vs always Same',.5*(np.sign(b['delta'])-1)*d)
    stat('prestate-only policy vs always Cross',.5*(np.sign(b['delta'])+1)*d)
    for name in (-1,0,1):
        mask = np.sign(b['delta'])==name
        stat('fixed-sign forecast group '+str(name),d[mask])
    for r,q in [(1,1),(1,-1),(-1,1),(-1,-1)]:
        mask = (f['sign']==[r,q]).all(1)
        stat('Same−Cross by observed pulse signs '+str((r,q)),d[mask])


if __name__=='__main__':
    forecast_batches(load('forecast'),'blind',signs_hidden)
