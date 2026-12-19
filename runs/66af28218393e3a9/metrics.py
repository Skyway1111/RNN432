"""Per-start sufficient statistics. All ratios and cosines aggregate within cell first."""
import sys
from time import process_time

import numpy as np

from decide import ARMS, panels
from forces import order_pairs
from task import CELLS, START, STOPS, TMP, kernel


def dot(a,b):
    return np.sum(a*b,axis=-1)


def sign(x,y):
    return .5+.5*np.mean(np.sign(x)*np.sign(y),axis=-1)


def split(a,b):
    return (dot(a[:,0],b[:,1])+dot(a[:,1],b[:,0]))/2


def read(kind,seeds,d,n):
    rows = []
    for s in seeds:
        with np.load(TMP/f'{kind}-{s}-{d}-{n}.npz') as z:
            rows.append(dict(z))
    return {k:np.stack([v[k] for v in rows]) for k in rows[0]}


class Cell:
    def __init__(self,d,n,seeds):
        self.d, self.n, self.seeds = d,n,seeds
        self.stats = {}

    def add(self,k,u,v=1,w=None):
        # Summed numerator / sqrt(summed denominator 1 times summed denominator 2).
        assert k not in self.stats,k
        z = np.stack(np.broadcast_arrays(u,v,v if w is None else w),axis=1)
        assert z.shape == (len(self.seeds),3) and np.isfinite(z).all(), k
        self.stats[k] = z

    def cosine(self,k,a,b,inner=dot):
        self.add(k,inner(a,b),inner(a,a),inner(b,b))

    def response(self,k,x,ref,inner=dot):
        den = inner(ref,ref)
        self.add(k,inner(x,ref),den)
        self.add(k+'.ratio2',inner(x,x),den)
        self.add(k+'.mse',inner(x-ref,x-ref),den)
        self.cosine(k+'.cos',x,ref,inner)
        if inner is dot:
            self.add(k+'.sign',sign(x,ref))

    def weights(self):
        n,d = self.n,self.d
        r = slice(d,d+d*d)
        fr = read('force',self.seeds,d,n)
        tr = read('train',self.seeds,d,n)
        np.testing.assert_array_equal(fr['w'],tr['initial'])
        for k,v in zip('count ties borders high F L I J'.split(),tr['counts'].T):
            self.add('rows.'+k,v)
        for j,k in enumerate(('fnorm','lnorm','fscale','lscale','udose','vdose')):
            self.add('match.'+k,tr['scale'][:,:,j].mean(1))
        self.add('match.maxerr',abs(tr['scale'][:,:,4]-tr['scale'][:,:,5]).max(1))
        g = dict(zip(fr['keys'][0],fr['g'].transpose(2,0,1,3)))
        zero = fr['zero'].reshape(len(self.seeds),2,-1)
        geom = kernel(n)
        pairs = order_pairs(n)
        groups = dict(F=pairs.max(1)==1,L=pairs.min(1)==n-2,
                      I=pairs.min(1)==0,J=pairs.max(1)==n-1)
        orbits = []
        for j,prefix in enumerate(('D','D2')):
            mat = fr['pairs'][:,:,j]
            parts = {k:mat[:,:,mask].sum(2)/len(pairs) for k,mask in groups.items()}
            parts['all'] = mat.mean(2)
            orbits.append(parts)
            for k in groups:
                self.response(prefix+'.'+k,parts[k],parts['all'],split)
            for a,b in ('LF','JI'):
                self.response(prefix+'.'+a+b,parts[a]-parts[b],parts['all'],split)
        hard,pair = orbits
        self.response('D2.vs.D',pair['all'],hard['all'],split)
        self.cosine('G.zero',zero[:,0],zero[:,1])
        for k,h in [('BC','pair'),('NZ','hard')]:
            a,b = k
            x,y = g[a][:,:,r],g[b][:,:,r]
            self.cosine('G.'+h,x,y,split)
            self.cosine('G.'+h+'.unadjusted',x.mean(1),y.mean(1))
            for j in (0,1):
                self.cosine('G.'+h+'.panel'+str(j),x[:,j],y[:,j])
            def normalized(v,key):
                return v.mean(1)/(np.sqrt(g['v'+key][:,:,r].mean(1))+1e-8)
            self.cosine('G.'+h+'.adam',normalized(x,a),normalized(y,b))
            diff = (pair if k=='BC' else hard)['all'][:,:,r]
            self.add('G.'+h+'.strength2',split(diff,diff),split(x+y,x+y))
            self.cosine('G.'+h+'.orbit',x+y+diff,x+y-diff,split)
            for arm in k:
                self.add('G.snr.'+arm,split(g[arm][:,:,r],g[arm][:,:,r]),
                         dot(g[arm][:,:,r].mean(1),g[arm][:,:,r].mean(1)))
        self.cosine('G.last',g['b'][:,:,r],g['c'][:,:,r],split)
        self.cosine('G.two',g['twob'][:,:,r],g['twoc'][:,:,r],split)

        for index,step in enumerate(STOPS,1):
            w,grad,adam = tr['snap'][:,index].astype(float).transpose(1,2,0,3)
            moved = dict(zip(ARMS,w-fr['w'][None]))
            key = str(step)+'.'
            for a,b in ('NZ','BC','NK','NR','NA','ZA'):
                h,j = moved[a],moved[b]
                self.cosine(key+a+b+'.r',h[:,r],j[:,r])
                self.cosine(key+a+b+'.all',h,j)
                for suffix,sl in [('r',r),('i',slice(d)),('o',slice(d+d*d,None)),('all',slice(None))]:
                    self.add(key+a+b+'.s'+suffix,sign(h[:,sl],j[:,sl]))
                if a+b in ('NZ','BC'):
                    i0,i1 = ARMS.index(a),ARMS.index(b)
                    for label,data in [('grad',grad),('adam',adam)]:
                        self.cosine(key+a+b+'.'+label,data[i0,:,r],data[i1,:,r])
                    if index==1:
                        for label,bank in [('grad',1),('adam',2)]:
                            z = tr['snap'][:,0,bank].astype(float)
                            self.cosine('1.'+a+b+'.'+label,z[:,i0,r],z[:,i1,r])
            # Actual movements caused by matched edits.
            dz = moved['Z']-moved['N']
            dk = moved['K']-moved['N']
            for arm in 'FLIJKfluvRA':
                self.response(key+'Z.'+arm,moved[arm]-moved['N'],dz)
            for arm in 'fluv':
                self.response(key+'K.'+arm,moved[arm]-moved['N'],dk)
            for a,b in ('LF','JI','lf','vu'):
                ref = dk if a.islower() else dz
                self.response(key+'diff.'+a+b,moved[a]-moved[b],ref)
            # Individual recurrent connections, direct forecast and simpler alternatives.
            for j,k in enumerate('BC'):
                truth = moved[k][:,r]
                own = g[k][:,:,r].mean(1)
                sub = k.lower()
                preds = {'G':own,'other':np.roll(own,1,axis=0),'zero':zero[:,j],
                         'H':geom[j,2,-1]*g['H'][:,:,r].mean(1),
                         'last':g[sub][:,:,r].mean(1),'two':g['two'+sub][:,:,r].mean(1),
                         'A':g['A'][:,:,r].mean(1),'hard':g['NZ'[j]][:,:,r].mean(1),
                         'P':-g['P'][:,:,r].mean(1),'Adam':own/(np.sqrt(g['v'+k][:,:,r].mean(1))+1e-8),
                         'first':tr['snap'][:,0,1,ARMS.index(k),r]}
                for name,v in preds.items():
                    self.add(key+'sign.'+k+'.'+name,sign(truth,v))
                    self.cosine(key+'cos.'+k+'.'+name,truth,v)
                self.add(key+'still.'+k,np.mean(truth==0,1))
            for h,p in [('NZ',hard),('NK',pair),('FL',hard),('IJ',hard),('fl',pair),('uv',pair)]:
                a,b = h
                truth = moved[a]-moved[b]
                est = p['all'] if a=='N' else (p['L']-p['F'] if a!='I' else p['J']-p['I'])
                pred = est.mean(1)
                self.add(key+'predict.'+h,sign(pred,truth))
                self.add(key+'predict.'+h+'.r',sign(pred[:,r],truth[:,r]))
                self.add(key+'predict.'+h+'.allD',sign(hard['all'].mean(1),truth))
                self.add(key+'predict.'+h+'.other',sign(np.roll(pred,1,axis=0),truth))
                self.cosine(key+'predict.'+h+'.cos',pred,truth)
                self.add(key+'predict.'+h+'.still',np.mean(truth==0,axis=1))

    def choices(self):
        raw = np.array([np.load(TMP/f'decide-{s}-{self.d}-{self.n}.npy') for s in self.seeds])
        old = raw[:,:,0]%16
        expected = np.array([[q[k] for x,q in panels(self.n)] for k in 'NZ'])
        def count(mask):
            return np.sum(mask,axis=(1,2))
        for t,step in enumerate(STOPS):
            offset = 1+len(ARMS)*t
            z = dict(zip(ARMS,raw[:,:,offset:offset+len(ARMS)].transpose(2,0,1,3)))
            c = {k:v%16 for k,v in z.items()}
            ok = {k:v<16 for k,v in z.items()}
            dc = c['N']!=c['Z']
            both = dc & (c['N']!=old) & (c['Z']!=old)
            hard = dc & ok['N'] & ok['Z']
            key = str(step)+'.'
            for label,cond in [('disagree',dc),('strictdis',hard),('bothdis',both)]:
                self.add(key+label,count(cond))
            for k in ARMS:
                v = c[k]
                for name,mask in [('N',v==expected[0]),('Z',v==expected[1]),
                                  ('old',v==old),('tie',~ok[k]),('sameN',v==c['N']),
                                  ('newN',(v==c['N'])&(v!=old)),('sameZ',v==c['Z']),
                                  ('newZ',(v==c['Z'])&(v!=old))]:
                    self.add(key+'choice.'+k+'.'+name,count(mask)/(v.shape[1]*v.shape[2]))
                if k in 'FLIJKfluvRA':
                    for name,den in [('q',dc),('strictq',hard),('bothq',both)]:
                        match = den & (v==c['Z'])
                        if name=='strictq':
                            match &= ok[k]
                        self.add(key+name+'.'+k,count(match),count(den))
                    self.add(key+'keep.'+k,count(dc & (v==c['N'])),count(dc))
                    for j in (0,1):
                        self.add(key+'q'+str(j)+'.'+k,np.sum((dc&(v==c['Z']))[:,j],axis=1),dc[:,j].sum(1))
            for a,b in ('NZ','BC','NA','ZA','NR','NK','ZK'):
                pair = c[a]==c[b]
                err = c[a]!=expected[0]
                for name,mask in [('same',pair),('new',pair&(c[a]!=old)),('old',pair&(c[a]==old)),
                                  ('strict',pair&ok[a]&ok[b]),('strictnew',pair&ok[a]&ok[b]&(c[a]!=old)),
                                  ('bothchange',(c[a]!=old)&(c[b]!=old))]:
                    self.add(key+a+b+'.'+name,count(mask)/(pair.shape[1]*pair.shape[2]))
                self.add(key+a+b+'.err',count(pair&err),count(err))


def main():
    start = process_time()
    seeds = range(START,START+int(sys.argv[1]))
    allstats = []
    for d,n in CELLS:
        cell = Cell(d,n,seeds)
        cell.weights()
        cell.choices()
        if not allstats:
            keys = list(cell.stats)
        assert list(cell.stats)==keys
        allstats.append(np.array(list(cell.stats.values())))
    out = np.stack(allstats,axis=1)
    print('metrics',out.shape,'cpu_s',round(process_time()-start,4))
    np.savez_compressed(TMP/'metrics.npz',keys=keys,stats=out)


if __name__=='__main__':
    main()
