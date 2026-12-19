"""Error assignment and conditional identification are different denominators."""
from mistakes import *


def summarize(raw,assign):
    out = Table()
    n = len(raw)
    print('Supplement, starts',n,'order',REPEAT,'per arm blinded natural sequences')
    v = raw.sum(1)
    print('total, maximum, third, lower counts',v[:,:4].sum(0))
    h = {k:v[:,4+i] for i,k in enumerate(RIVAL)}
    l = {k:v[:,4+len(RIVAL)+i] for i,k in enumerate(FEATURES)}
    weight = v[:,0]
    for k in RIVAL:
        out.ratio('exact wrong '+k,h[k],weight)
        if k in FEATURES:
            out.ratio('log loss '+k,l[k],weight)
    for a,b in [('geometry','rank'),('both','margin')]:
        out.ratio('CE improvement '+a+' over '+b,l[b]-l[a],weight,0.)
        out.ratio('hit improvement '+a+' over '+b,h[a]-h[b],weight)
    u = assign[:,:,0,0].sum(1)
    for j,k in enumerate(ASSIGN):
        out.ratio('old assignment '+k,u[:,j+1],u[:,0],.525 if j==0 else None)
    for j in (1,2):
        out.ratio('old gain vs '+ASSIGN[j],u[:,1]-u[:,j+1],u[:,0],.010)
    print('pooled cross assignment and shift, indexes',SCOPE,ASSIGN)
    for k,v in zip(REPEAT[1:],assign.transpose(1,0,2,3,4)):
        for i in range(2):
            a = v[:,i].sum(0)
            print(k,('cross','shift')[i],a[:,0].astype(int))
            print((a[:,1:]/np.maximum(a[:,:1],1)).round(5))
            out.ratio(k+(' cross',' shift')[i],v[:,i,0,1],v[:,i,0,0])
    return out


if __name__=='__main__':
    task = sys.argv[1]
    if task=='audit':
        with np.load(HERE/'errors.npz') as z:
            summarize(**dict(z))
    else:
        assert task in ('held','dev')
        d = concat(True,8,'extra') if task=='dev' else concat(False,N-START,'extra',start=START)
        if task=='held':
            from bundle import write_archive
            write_archive(HERE,'errors',**d)
        summarize(**d)
