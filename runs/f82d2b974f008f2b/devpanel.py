"""In-range reproduction of the two d4 development panel checks. Excluded from observations."""
from train import *
from score import panels,measure,assess,combine,SCORED


def run():
    a = Chain(4,('N',),32)
    a.reset(init(4,DEV,32),0,DEV+200)
    a.advance(8192)
    s = a.state()[:,0]
    b,c = Chain(4,ARMS,32),Chain(4,PREDS,32)
    b.reset(s,8192,DEV+201)
    live = b.frames(8192,GRID[:6])
    c.reset(s,8192,DEV+201)
    pred = c.frames(8192,GRID[:3])
    np.testing.assert_array_equal(live['w'][:,:3,[0,-1]],pred['w'][:,:,[0,-1]])
    w = combine(live['w'],4)
    old = CACHE/'dev4.npz'
    if old.exists():
        cols = [ARMS.index(s) for s in ('N','U','M','H','D','A','B','J','E','F','V')]
        np.testing.assert_array_equal(data(old)['w'],w[:,:,cols])
    rows,metrics = [],[]
    for i in range(32):
        panel = panels(4,i,dev=True)
        if i<8:
            rows.append(measure(w[i,5],4,panel,4)[0].numpy())
        seq = []
        for k in range(3):
            z = measure(w[i,k],4,panel,4)[1]
            seq.append(assess(pred['w'][i,k],z,w[i,k,SCORED.index('J')],4,panel,'cpu').numpy())
        metrics.append(seq)
    m = np.sum(metrics,0)
    print('d4 dev quartet and iid seeds 5139600+i and 5139400+i')
    print('first 8 at +4096 N/M reversal and accuracy',np.mean(rows,0)[[0,2]][:,[0,4]])
    print('32 starts +8,+32,+128 P wrong F1',2*m[:,1,3]/(m[:,1,1]+m[:,1,9]))
    resources()


if __name__=='__main__':
    run()
