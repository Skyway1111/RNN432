"""Replay a whole case from the committed count and estimate tables."""
from bench import *

def replay_saved():
    f=np.load(HOME/'summary.npz')
    prewarm()
    for b,j,s,w,c in cases():
        np.testing.assert_equal(c,f['c'][b,j])
        guess=forecast(b,j,s,w,c)
        t=reference(b,j,s,w,c)
        agg=np.stack([cond(p,c) for p in guess['p']])
        np.testing.assert_equal(f['est'][b,j,s],agg.astype('f4'))
        np.testing.assert_equal(f['mac'][b,j,s],guess['mac'])
        np.testing.assert_equal(f['count'][b,j,s],t['count'])
        occ=t['active'].mean(0).reshape(-1,10,16).sum(2)
        np.testing.assert_equal(f['active'][b,j,s],(320+16*occ[:,:9].sum(1)+10*occ[:,9]).astype('f4'))
        print('Saved forecast and cost replay',NETS[b],j,SCALES[s],len(c),'contexts,',NHALF*t['count'].size,'FP64 decisions.')
        break

if __name__=='__main__': replay_saved()
