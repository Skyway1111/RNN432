"""Does rounding just one contraction reproduce the sign and scale of recurrent gradient errors?"""
import numpy as np


def tf32(x):
    # Retain ten fraction bits with nearest-even rounding.
    b = x.astype('f').view(np.uint32)
    return ((b+0xfff+((b>>13)&1))&np.uint32(0xffffe000)).view(np.float32).astype(float)


def contractions(d,h):
    qd,qh = tf32(d),tf32(h)
    return np.stack([a.T@b for a,b in ((d,h),(qd,h),(d,qh),(qd,qh))])


def from_proof(z):
    raw = z['local_raw'].reshape(len(z['ages']),-1,14,432).astype(float)
    masks = np.unpackbits(z['masks'],axis=-1)
    out = []
    for k,(x,y,mask) in enumerate(zip(z['inputs'],z['labels'],masks[:,0])):
        w = raw[k,0,0]
        a,r,o = w[:16],w[16:272].reshape(16,16),w[272:].reshape(10,16)
        h = [np.zeros((len(x),16))]
        for col in x.astype(float).T:
            h.append(np.maximum(h[-1]@r.T+col[:,None]*a,0))
        logits = h[-1]@o.T
        prob = np.exp(logits-logits.max(axis=1,keepdims=True))
        prob /= prob.sum(axis=1,keepdims=True)
        prob[np.arange(len(y)),y] -= 1
        dz = (prob/len(y))@o
        d = []
        for j in reversed(range(1,10)):
            d.append(dz*mask[:,j])
            dz = d[-1]@r
        guesses = contractions(np.vstack(d[::-1]),np.vstack(h[1:-1]))
        g = raw[k,0,3,16:272].reshape(16,16)
        residual = np.linalg.norm(guesses-g,axis=(1,2))
        out.append(residual/residual[0])
    print('NumPy FP64 factors first seed, recurrent error L2 vs stock normalized to plain')
    print('age, neither/delta only/h only/both TF32 (nearest-even)')
    print(np.column_stack([z['ages'],out]))


def describe(ages,native,strict,ref,g10):
    print('shared optimizer. median absolute L2 distances, by age, between')
    print('C:G (cuDNN and grouped), C:G10, C0:G, C:C0, G:G10')
    for idx,label in enumerate(('W','m','v')):
        print(label)
        rows = []
        for pair in [(native,ref),(native,g10),(strict,ref),(native,strict),(ref,g10)]:
            a,b = pair
            rows.append(np.median(np.linalg.norm(a[:,:,idx].astype(float)-b[:,:,idx],axis=-1),axis=1))
        print(np.column_stack([ages,*rows]))
