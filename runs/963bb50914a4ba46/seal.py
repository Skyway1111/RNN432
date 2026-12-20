"""Make a compact manifest for independent cache and schedule verification."""
import json,sys
from common import *

def seal(paths):
    entries=[]
    for p in paths:
        text=Path(p).read_text().splitlines()
        for l in text:
            if l.startswith('controls'):
                controls=json.loads(l.partition(' ')[2])
            if l.startswith('{'):
                entries.append(json.loads(l))
    cuts=[]
    rivals=[]
    for i,row in enumerate(entries):
        assert i==row['index']
        assert row['w0']==digest(initial(KEY+i))
        arms=[('o'+str(i),'own')]
        if 'upper' in row:
            arms+=[('u'+str(i),'upper'),('w'+str(i),'w0order')]
        for tag,k in arms:
            bits=np.load(cache/f'mask-{tag}.npy')
            assert row[k]==digest(bits) and bits.shape==(LENGTH,128)
        if i%2==0:
            cuts.append((mask(f'o{i}')!=mask(f'o{i+1}')).mean())
        rivals.append(np.load(cache/f'vf{i}.npy'))
    for k in 'rgslx':
        assert controls[k]==digest(np.load(cache/f'mask-{k}.npy'))
    data={str(i): {k:v for k,v in r.items() if 'cpu' not in k} for i,r in enumerate(entries)}
    data['global']={k:v for k,v in controls.items() if k!='cpu'}
    data['forecast_weights']=digest(np.stack(rivals))
    (cache/'seal.json').write_text(json.dumps(data,sort_keys=True,indent=1)+'\n')
    print('n',len(entries),'manifest',hashlib.sha256((cache/'seal.json').read_bytes()).hexdigest())
    print('own vs wrong swaps differing',np.min(cuts),np.mean(cuts),np.max(cuts))
    print('CPU',[(k,round(sum(d.get(k,0) for d in entries),3)) for k in ['own_cpu','w0_cpu','upper_cpu']])

if __name__=='__main__':
    seal(sys.argv[1:])
