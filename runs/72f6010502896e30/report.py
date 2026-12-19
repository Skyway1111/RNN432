"""Reference-corrected, paired estimates. Maximum standardized bootstrap bands on locked contrasts."""
import csv
import sys
from time import process_time
from study import *
from warning import WATCH

PANEL=('bases','ordinary','2160041')
NAMES=('clean','.002','.004')
RANK=('sweep','three','frozen','once','stagger')
FIELDS=('suite','scale','level','measure','method','relative_to')
def divide(x,y):
    return np.divide(x,y,out=np.full_like(x,np.nan,dtype=float),where=y!=0)

def bands(values):
    safe=np.where(np.isfinite(values),values,np.nan)
    return np.nanquantile(safe,(.025,.975),axis=0)

def bootstrap(n,B,root):
    gen=rng(2419000,root)
    # Keep the measured diagnostic panel and its paired scales in every resample.
    h=48 if root<6 else 64
    blocks=(h,n-h) if n>h else (n,)
    return np.hstack([gen.multinomial(h,np.full(h,1./h),size=B) for h in blocks]).astype(float)

class Contrast:
    def __init__(self):
        self.names=[]
        self.numer=[]
        self.denom=[]
    def add(self,name,x,y=1.):
        x=np.asarray(x,float)
        if x.ndim==1:x=x[:,None]
        if np.ndim(y)==1:y=y[:,None]
        y=np.broadcast_to(y,x.shape)
        self.names.extend(name)
        self.numer.append(x)
        self.denom.append(y)
    def evaluate(self,w,band=0):
        x=np.hstack(self.numer)
        y=np.hstack(self.denom)
        assert x.shape==y.shape and x.shape[0]==w.shape[1] and x.shape[1]==len(self.names)
        out=divide(x.sum(0),y.sum(0))
        u=divide(w@x,w@y)
        lo,hi=bands(u)
        summary=np.stack([out,lo,hi],1)
        rows=[(*name,*r) for name,r in zip(self.names,summary)]
        if band:
            chosen=np.array([bool(band(n)) for n in self.names])
            ix=np.nonzero(chosen)[0]
            return rows,([self.names[j] for j in ix],out[ix],u[:,ix])
        return rows

def simultaneous(blocks):
    names=[n for a,b,c in blocks for n in a]
    point=np.concatenate([p for a,p,c in blocks])
    boot=np.hstack([x for _,_,x in blocks])
    assert np.isfinite(boot).all() and np.isfinite(point).all()
    sd=boot.std(0,ddof=1)
    centered=boot-point
    maxt=np.abs(centered/np.maximum(1e-30,sd)).max(1)
    cutoff=np.quantile(maxt,.95)
    lo=point-cutoff*sd
    hi=point+cutoff*sd
    return [(*name,p,l,h,s,cutoff) for name,p,l,h,s in zip(names,point,lo,hi,sd)]

def primary(name):
    suite,scale,k,measure,m,c=name
    if suite=='example':
        return scale=='.002' and m=='sweep' and measure=='risk' and c in ('dense','warm32')
    if suite!='bases':return False
    if measure=='risk':
        if m=='line':return c in ('dense','warm64')
        if m=='sweep':
            return c in ('dense','warm32') or (k>=6 and c in ('line','stagger'))
    if measure=='conditional':return m=='sweep' and c in ('stagger','three')
    if measure=='capture':return m=='first' and c=='lead'
    return False

def broader(name):
    suite,scale,k,measure,m,c=name
    if primary(name):return True
    if suite in BASES:
        return measure=='risk' and ((m=='sweep' and c in ('dense','warm32')) or
                                    (m=='line' and c in ('dense','warm64')))
    if measure=='risk':
        if m=='line':return c in ('dense','warm64','warm32')
        if m=='sweep':
            return c in ('dense','warm32','cold32','worst32','active','line','stagger','lattice',
                         'fastest32','refined','lattice2','stagger2')
        return m=='checkall' and c=='line'
    if measure=='capture':return m=='first' and c in ('lead','short','velocity','raw','uniform','latest')
    if measure=='conditional':return m=='sweep' and c in ('stagger','three')
    if measure=='factor':return c in ('dense','random_stagger','chosen_stagger','random_sweep')
    if measure=='grid':return c in ('dense','old_capped','old_complete','chosen_complete')
    return False

def fastest(t):
    check=t['recheck']
    planned=t['matched'][:len(check),:,0,1]
    kspeed=check[:,:,:,[5,8,9]].min(3)
    count=16*np.ceil(np.median(check[:,:,:,0]*planned[:,:,None]/kspeed,axis=2)/16)
    return np.maximum.reduce([t['direct'][:,:,0,1],planned,count]),count

def read(g,dev=False):
    key=(0 if g<12 else 12 if g<15 else 15) if dev else g
    o,t,p,r,d=(load(OUT/f'{tag}{key}.npz') for tag in ('obs','time','forecast','rep','cond'))
    np.testing.assert_array_equal(p['W'],o['W'])
    n=int(o['n'])
    y=o['hits'].sum(1)/n
    v=y*(1-y)*n/(n-1)
    pred=p['model'][:,:,:,0]
    pay=p['model'][:,:,:,1]
    err=(pred-y[:,None,None])
    loss=err**2-v[:,None,None]/n
    chance=v[:,None]/(CAPS//2880)
    outer=load(OUT/f'outer{key}.npz')['records'] if g<12 else None
    swap=load(OUT/f'swap{key}.npz')
    return dict(g=g,o=o,t=t,p=p,r=r,d=d,outer=outer,swap=swap,y=y,v=v,e=err,L=loss,B=chance,cost=pay,n=n)

def report_cell(suite,scale,G,weights,core,checks):
    def stack(f):return np.concatenate([f(u) for u in G])
    def data(tag):return stack(lambda z:z[tag])
    C=Contrast()
    def add(measure,m,c,x,y=1.,levels=None):
        if levels is None: levels=range(9) if np.ndim(x)==2 and x.shape[1]==9 else (8,)
        names=[(suite,scale,k,measure,m,c) for k in levels]
        C.add(names,x,y)
    L,V,Y,E,dense,cost=map(data,('L','v','y','e','B','cost'))
    matched=stack(lambda u:u['t']['matched'])
    act=stack(lambda u:u['r']['active'])
    clock=stack(lambda u:u['t']['clock'])
    n=G[0]['n']
    collapsed=V[:,None]/((CAPS-272)//2368)
    active=V[:,None]/((CAPS[None]-272)//act[:,None])
    for j,m in enumerate(METHODS):
        l=L[:,:,j]
        add('risk',m,'dense',l,dense)
        add('risk',m,'actual',l,V[:,None]/np.maximum(1,cost[:,:,j]//2880))
        add('bias',m,'absolute',E[:,:,j])
        if j<2:
            add('risk',m,'collapsed',l,collapsed)
            add('risk',m,'active',l,active)
            add('risk',m,'warm64',l,V[:,None]/matched[:,:,j,0])
            add('risk',m,'warm32',l,V[:,None]/matched[:,:,j,1])
            add('risk',m,'cold64',l,V[:,None]/matched[:,:,j+2,0])
            add('risk',m,'cold32',l,V[:,None]/matched[:,:,j+2,1])
            add('risk',m,'worst32',l,V[:,None]/np.maximum(16,16*np.ceil(stack(lambda u:
                (u['t']['clock'][:,:,:,j]*u['t']['rows'][:,:,:,1]/u['t']['clock'][:,:,:,5]).max(2))/16)))
            s=stack(lambda u:u['p'][m])
            credit=cost[:,:,j]-s[:,:,5] if j==0 else s[:,:,10]
            add('risk',m,'both_active',l,V[:,None]/np.maximum(1,(credit-272)//act[:,None]))
        if j>=1:add('risk','sweep',m,L[:,:,0],l)
    add('risk','line','stagger',L[:,:,1],L[:,:,4])
    add('risk','line','flow',L[:,:,1],L[:,:,2])
    add('risk','line','refined',L[:,:,1],L[:,:,3])
    add('mse','sweep','absolute',L[:,:,0])
    add('mse','line','absolute',L[:,:,1])
    add('mse','iid','absolute',dense)
    add('mse','reference','absolute',V/n)
    add('accuracy','reference','mean',Y)
    add('active','pilot','ops',act)
    emp=stack(lambda u:u['r']['empirical'])
    counts=np.concatenate([matched[:,:,0],np.broadcast_to(16*((CAPS//2880+15)//16),(len(V),9))[:,:,None]],axis=2)
    for j,c in enumerate(('empirical64','empirical32','rounded_dense')):
        losses=(emp[:,:,j]/counts[:,:,j]-Y[:,None])**2-V[:,None]/n
        add('risk','sweep',c,L[:,:,0],losses)
        add('risk',c,'expected',losses,V[:,None]/counts[:,:,j])
    alt=stack(lambda u:u['p']['ablate'])
    for j,m in enumerate(DIAG):
        l=(alt[:,:,j,0]-Y[:,None])**2-V[:,None]/n
        add('risk',m,'dense',l,dense[:,[0,3,8]],(0,3,8))
        add('spend',m,'cap',alt[:,:,j,1]/CAPS[[0,3,8]],levels=(0,3,8))
    rank=stack(lambda u:u['d']['rank'])
    exact=stack(lambda u:u['d']['exact'][:,0])
    for j,m in enumerate(RANK):
        if j:
            add('conditional','sweep',m,rank[:,0,0],rank[:,j,0])
            add('risk','sweep','matched_'+m,L[:,8,0],(rank[:,j,5]-Y)**2-V/n)
        for h,t in enumerate(('line_mse','cell_mse','mae','signed')):
            add(t,m,'rank',rank[:,j,h])
        add('bias',m,'same_grid',rank[:,j,5]-Y)
    x=rank[:,0,5]-exact
    o=exact-Y
    for key,y in zip(('inner','outer','cross'),(x*x,o*o-V/n,2*x*o)):add('split','sweep',key,y,dense[:,8])
    probe=stack(lambda u:u['p']['probe'][:,0])
    probeL=(probe-Y)**2-V/n
    add('risk','checkall','dense',probeL,dense[:,8])
    add('risk','checkall','line',probeL,L[:,8,1])
    add('bias','checkall','absolute',probe-Y)
    # Diagnostic subsamples are prefixes in every base. Zeros outside mask for paired ratios.
    def prefix(f):
        def grow(u):
            a=f(u)
            return np.pad(a,((0,len(u['y'])-len(a)),)+((0,0),)*(a.ndim-1))
        return stack(grow)
    warn=prefix(lambda u:u['d']['warn'])
    valid=prefix(lambda u:np.ones(len(u['d']['warn'])))
    robust=prefix(lambda u:fastest(u['t'])[0])
    add('risk','sweep','fastest32',L[:,:,0]*(robust>0),V[:,None]*(robust>0)/np.maximum(1,robust))
    mass=warn[:,:,7]
    for j,m in enumerate(WATCH):
        add('capture',m,'lead',mass[:,j],mass[:,2])
        add('capture',m,'all',mass[:,j],mass[:,0])
        add('mass',m,'absolute',mass[:,j],valid)
        add('cost',m,'base_probe_ops',warn[:,j,1],valid)
        add('cost',m,'extra_ops',warn[:,j,2],valid)
        add('cost',m,'share',warn[:,j,1]+warn[:,j,2],valid*CAPS[8])
        add('count',m,'selected',warn[:,j,0],valid)
        add('miss',m,'starters',warn[:,j,5],valid)
        add('corrected',m,'shift',warn[:,j,3],valid)
        add('corrected',m,'tail_mse',warn[:,j,12]+warn[:,0,11]-warn[:,j,11],warn[:,0,11])
        add('recheck',m,'mse_line',(((E[:,8,1]-warn[:,j,3])**2-V/n)*valid),L[:,8,1]*valid)
    add('capture','first','short',mass[:,8],mass[:,13])
    add('capture','first','velocity',mass[:,8],mass[:,6])
    add('capture','first','raw',mass[:,8],mass[:,3])
    add('capture','first','scaled',mass[:,8],mass[:,14])
    add('capture','first','latest',mass[:,8],mass[:,4])
    add('capture','first','uniform',mass[:,8],mass[:,1])
    add('capture','certified','all',warn[:,0,6],mass[:,0])
    add('capture','third','all',warn[:,0,8],mass[:,0])
    add('capture','max','all',warn[:,0,9],mass[:,0])
    add('mass','before_any_crossing','absolute',warn[:,0,10],valid)
    add('diagnostic','line','mass',L[:,8,1]*valid,dense[:,8]*valid)
    add('diagnostic','line','remove_true_unchecked',
        ((E[:,8,1]-warn[:,0,13])*(E[:,8,1]-warn[:,0,14])-V/n)*valid,L[:,8,1]*valid)
    full=prefix(lambda u:u['d']['gap'])
    ok=prefix(lambda u:np.ones(len(u['d']['gap'])))
    parts=full[:,2:10].reshape(-1,2,4)
    inner=parts.sum(2)
    outer=(full[:,:2]-Y[:,None])*ok[:,None]
    add('split','line','inner',inner[:,0]*inner[:,1],dense[:,8]*ok)
    add('split','line','outer',(outer[:,0]*outer[:,1]-V/n)*ok,dense[:,8]*ok)
    add('split','line','cross',(outer*inner[:,::-1]).sum(1),dense[:,8]*ok)
    add('split','line','total',L[:,8,1]*ok,dense[:,8]*ok)
    add('line_mse','line','ray',full[:,10],ok)
    for h,title in enumerate(('earlier','unchecked','checked','recovered')):
        add('part_signed','line',title,parts[:,:,h].mean(1),ok)
        add('part_share','line',title,(parts[:,:,h]*inner[:,::-1]).mean(1),dense[:,8]*ok)
    lay=prefix(lambda u:u['p']['layouts'][:,:,:,0])
    variants=((lay-Y[:,None,None])**2-V[:,None,None]/n).mean(2)
    add('risk','unselected','dense',variants*valid[:,None],dense*valid[:,None])
    add('risk','sweep','unselected',L[:,:,0]*valid[:,None],variants*valid[:,None])
    # Independent ten-step rerating on the same first starts in every base.
    q=prefix(lambda u:u['r']['recheck'].sum(1)/u['r']['n'])
    valid2=prefix(lambda u:np.ones(len(u['r']['recheck'])))
    rep_n=G[0]['r']['n']
    var=q*(1-q)*rep_n/(rep_n-1)
    for j,m in enumerate(('sweep','line')):
        loss2=((E[:,:,j]+Y[:,None]-q[:,None])**2-var[:,None]/rep_n)*valid2[:,None]
        add('rerate',m,'dense',loss2,var[:,None]/(CAPS//2880))
        add('rerate',m,'first',L[:,:,j]*valid2[:,None],dense*valid2[:,None])
    levels=(0,3,8)
    k=list(levels)
    swap=stack(lambda u:u['swap']['results'])
    comparison=(swap[:,:,:,0]-Y[:,None,None])**2-V[:,None,None]/n
    for i,name in enumerate(('old_capped','old_complete','chosen_complete')):
        add('grid',name,'dense',comparison[:,:,i],dense[:,k],levels)
        add('grid_cost',name,'cap',swap[:,:,i,1]/CAPS[k],levels=levels)
        add('grid_done',name,'full',swap[:,:,i,2]/(110<<np.asarray(k)),levels=levels)
        add('grid','sweep',name,L[:,k,0],comparison[:,:,i],levels)
    add('grid','chosen_complete','old_complete',comparison[:,:,2],comparison[:,:,1],levels)
    add('grid','old_capped','old_complete',comparison[:,:,0],comparison[:,:,1],levels)
    oldtime=prefix(lambda u:u['swap']['audit'])
    add('grid_timer','old_complete','fp64',oldtime[:,:,1],oldtime[:,:,2],levels)
    if G[0]['outer'] is not None:
        source=prefix(lambda u:u['outer'])
        sampled=prefix(lambda u:np.ones(len(u['outer'])))[:,None]
        target=dense[:,k]*sampled
        ry=((source[:,:,0]-Y[:,None])**2-V[:,None]/n)*sampled
        py=((source[:,:,3]-Y[:,None])**2-V[:,None]/n)*sampled
        sy=L[:,k,0]*sampled;ty=L[:,k,4]*sampled
        for h,l in zip(('random_sweep','random_stagger','chosen_sweep','chosen_stagger'),(ry,py,sy,ty)):
            add('factor',h,'dense',l,target,levels)
        add('factor','random_sweep','random_stagger',ry,py,levels)
        add('factor','chosen_sweep','chosen_stagger',sy,ty,levels)
        add('factor','chosen_sweep','random_sweep',sy,ry,levels)
        add('factor','chosen_stagger','random_stagger',ty,py,levels)
        add('factor','line_variance','total_variance',source[:,:,7],V[:,None]*sampled,levels)
        add('factor','interaction','dense',sy-ty-ry+py,target,levels)
    describe_timing(suite,scale,G,L,V,dense,cost,clock,matched,checks)
    rows,sim=C.evaluate(weights,broader)
    core.append(sim)
    return rows

CFIELDS=('suite','scale','level','method','work','peak','active','completed','fraction_stopped',
         'warm_us','cold_us','fresh64','fresh32','bound32','recheck32','recheck_rate','recheck_ratio','fastest32','max_error','refined_dense_over')
def describe_timing(suite,scale,G,L,V,dense,cost,clock,matched,checks):
    def join(section,field):return np.concatenate([u[section][field] for u in G])
    check=join('t','recheck')
    direct=join('t','direct')
    upper,fast=map(np.concatenate,zip(*(fastest(u['t']) for u in G)))
    sel=np.concatenate([np.arange(len(u['t']['direct']))+b*len(G[0]['y']) for b,u in enumerate(G)])
    for k,B in enumerate(CAPS):
        actual=direct[:,k,0,1]
        rate=check[:,k,:,0]/check[:,k,:,5]
        worst=upper[:,k]
        for j,title in enumerate(METHODS):
            extra=[np.nan]*14
            if j<2:
                s=join('p',title)
                active=cost[:,k,j]-s[:,k,5] if j==0 else s[:,k,10]
                full=(110<<k) if j==0 else 45*(2,4,8,16,24,48,72,144,288)[k]
                extra[:7]=[active.mean(),s[:,k,1].mean()/full,(s[:,k,1]<full).mean(),
                           np.median(clock[:,k,:,j])/1e3,np.median(clock[:,k,:,j+2])/1e3,
                           np.median(matched[:,k,j,0]),np.median(matched[:,k,j,1])]
                if j==0:
                    extra[7:13]=[np.median(worst),np.median(actual),np.median(rate),
                               L[sel,k,0].mean()/np.mean(V[sel]/worst),np.median(fast[:,k]),
                               np.max(join('d','rank')[:,0,4]) if k==8 else np.nan]
            elif j in (4,5):extra[3]=np.median(clock[:,k,:,j+2])/1e3
            elif j==3:
                extra[2]=(join('p','rank')[:,k,0]<join('p','rank')[:,k,1]).mean()
                extra[13]=(join('p','rank')[:,k,2]>B).mean()
            checks.append((suite,scale,k,title,cost[:,k,j].mean(),cost[:,k,j].max(),*extra))

def write(path,columns,rows):
    def fmt(x):
        if isinstance(x,(float,np.floating)):
            return '-' if not np.isfinite(x) else f'{x:.11g}'
        return x
    with path.open('w') as f:
        data=csv.writer(f,delimiter='\t',lineterminator='\n')
        data.writerow(columns)
        for r in rows:
            assert len(r)==len(columns)
            data.writerow([fmt(x) for x in r])

def make(dev=False):
    B=80 if dev else 20000
    point=[];clocks=[];joint=[]
    data=[read(g,dev) for g in GROUPS]
    t=process_time()
    n=len(data[0]['y'])
    weights=[bootstrap(n,B,b) for b in range(6)]
    for s in range(2):
        for j,name in enumerate(BASES):
            point+=report_cell(name,NAMES[s+1],[data[2*j+s]],weights[j],joint,clocks)
    allw=np.hstack(weights)
    for s in range(2):
        point+=report_cell('bases',NAMES[s+1],data[s:12:2],allw,joint,clocks)
    del weights,allw
    for g in range(12,17):
        b=6 if g<15 else 7
        s=NAMES[g-12] if g<15 else NAMES[g-14]
        w=bootstrap(len(data[g]['y']),B,b)
        point+=report_cell(PANEL[b-5],s,[data[g]],w,joint,clocks)
    def subset(block):
        names,est,boot=block
        sel=np.array([primary(n) for n in names],bool)
        return [n for n in names if primary(n)],est[sel],boot[:,sel]
    family=simultaneous(list(map(subset,joint)))
    assert len(family)==108,len(family)
    expanded=simultaneous(joint)
    write(OUT/'risk.tsv',FIELDS+('value','lo','hi'),point)
    write(OUT/'joint.tsv',FIELDS+('value','lo','hi','sd','cutoff'),family)
    write(OUT/'broader.tsv',FIELDS+('value','lo','hi','sd','cutoff'),expanded)
    write(OUT/'clock.tsv',CFIELDS,clocks)
    print(len(point),'point',len(family),'joint',len(expanded),'extended',len(clocks),'clocks',round(process_time()-t,2),flush=True)

if __name__=='__main__':
    make('dev' in sys.argv)
