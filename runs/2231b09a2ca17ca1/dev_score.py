import sys
from spec import *

z = load(CACHE/sys.argv[1])
steps = [128,512,1024,2048,4096,8192,16384,32768,65536,131072][:z['w'].shape[2]]
n = int(sys.argv[2])
a = len(z['arms'])
k = list(z['arms']).index('C')
j = list(z['arms']).index('A')
print('dev only','starts',len(z['w']),'panel',n)
print('step arms',z['arms'])
def show(label,d): print(label,' '.join(f'{v:.4f}' for v in d))
for i,t in enumerate(steps):
    rows=[]
    for h,models in enumerate(z['w'][:,:,i]):
        x = np.random.default_rng(DEV+600+h).normal(size=(n,10))
        y = x.argsort(1)[:,-2]
        win=[]
        std=[]
        rms=[]
        for w in models:
            w = unpack(w)
            code,p = field.states(w,x)
            win.append(p.argmax(1))
            std.append((code[-1]@w.Wo.T).std(1).mean())
            c,r = sites(w)
            rms.append(np.sqrt(np.mean((impulse.pulse(w)[0][c]-1)**2)))
        q = np.stack(win)
        rows.append(np.column_stack([(q==y).mean(1),(q==q[k]).mean(1),(q==q[j]).mean(1),std,rms]))
    print(t)
    for label,d in zip(('acc','sameC','sameA','sigma','RMS'),np.mean(rows,axis=0).T):
        show(label,d)
    if 'stats' in z:
        show('L1',z['stats'][:,:,i,1].mean(0))
