"""Refresh the embedded uncertainty intervals directly from the frozen outcome arrays."""
import json
import sys
import re
from spec import *
from paired import counts


def summary(x,seed,scale=1):
    data=np.asarray(x)
    n=len(data)
    boot=(counts(n,seed)@data.reshape(n,-1)).reshape((-1,)+data.shape[1:])*scale
    return np.stack((boot[0],*np.quantile(boot[1:],[.025,.975],axis=0)),axis=-1).round(6).tolist()


def numbers(partial):
    rho=np.concatenate([load(ROOT/f'local_pred{k}.npz')['rho'] for k in (0,64)])
    w=load(ROOT/'work.npz')
    hit=w['data'][:,:,:,0]
    assert list(w['arms'][[0,1,-2,-1]])==['C','D','D*1.75','D*2']
    result=dict(noise=summary(1+rho[:,:,[2,3],0],BOOT+2),
                work=summary(hit[:,:,[1,-2,-1]]-hit[:,:,[0]],BOOT+50,100))
    if not partial or (ROOT/'late_obs.npz').exists():
        z=load(ROOT/'late_obs.npz')
        p=z['probe'][:,:,:,list(z['probe_keys']).index('elastic')]
        np.testing.assert_array_equal(z['arms'],['N','D','C','D/C'])
        result.update(nlate=len(p),late=summary(p[:,:,[1,3]]-p[:,:,[2]],BOOT+10))
    if not partial or (ROOT/'partner_obs.npz').exists():
        f=load(ROOT/'partner_pred.npz')
        z=load(ROOT/'partner_obs.npz')
        np.testing.assert_array_equal(z['arms'],['DP','DQ','P','Q','PD','QD','DPo','DQo'])
        obs=z['data'].mean(0)[:,:,:,0]
        delta=(obs[:,:,::2]-obs[:,:,1::2])*colors(z['mask'])[:,:,None]
        slots=f['slot']
        x=np.stack([delta[np.arange(len(slots)),f[key],:,slots] for key in ['low','high']],-1)
        result.update(npartners=len(x),partner=summary(x,BOOT+30,100))
    if not partial or (ROOT/'release_holdout.npz').exists():
        z=load(ROOT/'release_holdout.npz')
        np.testing.assert_array_equal(z['arms'],['N','D','C','D/C'])
        np.testing.assert_array_equal(z['steps'],[0,64,1024])
        h=z['data'][...,0].transpose(0,2,1)
        result.update(nrelease=len(h),release=summary(h[:,:,[1,3,0]]-h[:,:,[2]],BOOT+64,100))
    if not partial or (ROOT/'corr_obs.npz').exists():
        z=load(ROOT/'corr_obs.npz')
        np.testing.assert_array_equal(z['arms'][:4],['global','row','column','entry'])
        np.testing.assert_array_equal(z['steps'],[512,4096,8192,65536])
        h=z['metrics'][...,0].transpose(0,2,1)
        result.update(ngroup=len(h),group=summary(h[:,:,1:4]-h[:,:,:1],BOOT+6,100))
    return result


if __name__=='__main__':
    file=ROOT/'figure.html'
    raw=file.read_text()
    mode=sys.argv[1]
    out=json.dumps(numbers(mode=='draft'),separators=(',',':'))
    pat=r'(<script id="data" type="application/json">).*?(</script>)'
    updated,count=re.subn(pat,lambda m:m[1]+out+m[2],raw,flags=re.S)
    assert count==1
    if mode in ('draft','write'):file.write_text(updated)
    else:assert mode=='verify' and raw==updated
    print('Figure',mode,digest(np.frombuffer(out.encode(),np.uint8)))
