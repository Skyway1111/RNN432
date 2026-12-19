"""Development on the existing archives only."""
from common import *

def trace(w,j=None,I=None):
    a,r,o = unpack(w)
    J,B,g = select(w)
    if j is None:
        j,I = J,B
    e = a[j]*np.maximum(-r[:,j],0)
    q = abs(a)*o[:8].std(0)
    u = np.linalg.norm(o[:8].std(0)*e)/np.linalg.norm(q)
    return (f'j={j} a={a[j]:.2f} R={r[I,j].round(2)} ai={a[I].round(2)}'
            f' s={q[I].round(2)} A={g:.2f} all={u:.2f} fixed={select(w,j,I).gain:.2f}')
    
def main():
    with archive('memory') as z:
        prev = z['src'][:,5]
        saved = z['saved'][:z['w'].shape[1]]
        for arm in ('NC','IE','AC','AE'):
            key = np.where(saved[:,0]==arm)[0]
            ws = z['w'][:,key]
            series = np.column_stack([old(prev), *[old(cols) for cols in ws.transpose(1,0,2)]])
            print('memory',arm,'start N +',saved[key,1],(series>10).sum(0))
            for n in np.flatnonzero((series>10).any(1)):
                print(962000+n,' '.join('%.2g'%v for v in series[n]))
    with archive('cpu') as z:
        for seed,x,y in zip(z['seeds'],z['mid'],z['end']):
            if max(select(y).gain,select(x).gain)>2:
                print('CPU',seed,trace(x),trace(y))
    ws = previous()
    for idx in [-1,0,4,13,18,33,34,37,51,59,61,62]:
        states = ws[idx] if idx>=0 else np.stack([zoo(2,2**i) for i in range(12,21)])
        j,I,_ = select(states[-2]) if idx!=51 else select(states[5])
        print('s2' if idx<0 else idx,'retrospective',j,I)
        for t,w in enumerate(states):
            if idx>=0 and t not in [0,1,2,3,4,5,6,7,9,15,16]:
                continue
            print(t,trace(w,j,I))
            
if __name__=='__main__':
    main()
