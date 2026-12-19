"""Post hoc functional-equivalence sensitivity. Compare the actual and common prefixes."""
from time import process_time
import sys
from audit import transform,logits_and_mask
from rate import inputs
import closure
import line
from study import *
from report import NAMES,write

def trial(g,dev):
    start=process_time()
    w,a=inputs(g,dev)
    results=np.zeros((len(w),10,4))
    for i,v in enumerate(w):
        root=2400540 if dev else 2418100
        alt=transform(v,i,root+g)
        if i==0:
            x=rng(root+100,g).standard_normal((4096,10))
            original,_=logits_and_mask(v,x)
            altered,_=logits_and_mask(alt,x)
            np.testing.assert_allclose(original,altered,atol=1.e-9,rtol=1.e-11)
            np.testing.assert_array_equal(original.argmax(1),altered.argmax(1))
        for j in range(10):
            k=min(8,j)
            B=int(CAPS[k])
            name='sweep' if j<9 else 'line'
            old=int(a[name][i,k,1])
            y=a['model'][i,k,int(j==9),0]
            if j==9:
                grid=line.geometry(k)
                def solve(u,h,cap):return line.solve(u,grid[:h],line.schedule(k),cap)
            else:
                grid=closure.geometry(k)
                def solve(u,h,cap):return closure.solve(u,grid[:h],cap)
            z,c,_=solve(alt,len(grid),B)
            stop=int(c[1])
            common=z-y
            if stop!=old:
                count=min(stop,old)
                t,d,_=solve(alt if stop>old else v,count,closure.FULL)
                assert d[1]==count
                common=t-y if stop>old else z-t
            results[i,j]=z,stop-old,common,z-y
    save(OUT/f'gauge{g}.npz',results=results)
    print('gauge',g,len(w),sha(results),abs(results[:,:,2:]).max((0,1)),round(process_time()-start,2),flush=True)

def summarize():
    source=[(load(OUT/f'forecast{g}.npz'),load(OUT/f'obs{g}.npz'),load(OUT/f'gauge{g}.npz')) for g in GROUPS]
    groups=[(BASES[g//2],NAMES[g%2+1],[g]) for g in range(12)]
    groups.extend(('bases',NAMES[s+1],range(s,12,2)) for s in range(2))
    groups.extend(('ordinary',NAMES[g-12],[g]) for g in range(12,15))
    groups.extend(('2160041',NAMES[g-14],[g]) for g in range(15,17))
    rows=[]
    for name,scale,G in groups:
        n=int(source[0][1]['n'])
        y=np.concatenate([source[g][1]['hits'].sum(1)/n for g in G])
        V=y*(1-y)*n/(n-1)
        pred=np.concatenate([source[g][0]['model'] for g in G])
        data=np.concatenate([source[g][2]['results'] for g in G])
        for j in range(10):
            k=min(8,j)
            val,stops,common,diff=data[:,j].T
            changed=stops!=0
            obs=pred[:,k,int(j==9),0]
            np.testing.assert_allclose(diff,val-obs,atol=1.e-14,rtol=0)
            assert np.all(common[~changed]==diff[~changed])
            base=V.mean()/(CAPS[k]//2880)
            risk=[np.mean((v-y)**2-V/n)/base for v in (obs,val)]
            rows.append((name,scale,k,METHODS[int(j==9)],len(y),changed.sum(),max(abs(stops)),
                         max(abs(diff)),max(abs(common)),np.sqrt(np.mean(diff**2)),*risk))
    write(OUT/'gauge.tsv',('suite','scale','level','method','models','stops_changed','max_row_shift','max_score_shift',
           'max_common_shift','rms_shift','original_dense','transformed_dense'),rows)

if __name__=='__main__':
    if sys.argv[1]=='summary':summarize()
    else:
        for g in map(int,sys.argv[2:]):trial(g,sys.argv[1]=='dev')
