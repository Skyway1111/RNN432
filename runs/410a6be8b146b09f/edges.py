"""Signed and magnitude predictions, conditional cancellation, and controls."""
import numpy as np

from forecast import R
from signs import integrate
from stats import agree, cosine, other, power
from train import GRID


def delta(data, pair, t, use=R):
    a,b = pair
    j = GRID.index(t)
    return data[a][:,j,use]-data[b][:,j,use]


def top4(x,y):
    def biggest(a):
        return np.argsort(-abs(a),axis=1,kind='stable')[:,:4]
    p, q = biggest(x),biggest(y)
    overlap = (p[:,:,None]==q[:,None,:]).any(2).mean(1)
    sign = agree(np.take_along_axis(x,p,1),np.take_along_axis(y,p,1))
    return overlap, sign, p[:,0]==q[:,0]


def effects(a, f, b):
    print('\nP1 and P2 individual recurrent coordinates, H+ denotes ordinary P')
    h,g,s,m,r = ('P','H-'),('G+','G-'),('S+','S-'),('M+','M-'),('Pr','Qr')
    target = delta(a,'PQ',512)
    df = delta(f,'PQ',512)
    sign = agree(df,target)
    b.line('P1 PQ sign at 512',sign,('>',.75))
    b.line('P1 H forecast G sign at 512',agree(delta(f,h,512),delta(a,g,512)),('>',.75))
    for k,control in [('others',other(target)),('LD',delta(f,'LD',512)),('NZ',delta(f,'NZ',512))]:
        b.line('P1 PQ advantage over '+k,sign-agree(control,target),('>',.05))
    true = delta(a,h,512)
    err = [b.error(delta(a,ab,512),true) for ab in (g,s,m)]
    b.line('P2 G rel error vs H',err[0],('<',.55),computed=True)
    for k,c in zip(('S','M'),err[1:]):
        b.line('P2 '+k+' error minus G',c-err[0],('>',.15),computed=True)
        b.line(k+' rel error vs H',c,computed=True)

    p0 = f['P'][:,0]
    raw = integrate(p0).gradient[:,R]
    velocity = f['vP'][:,R]-f['vQ'][:,R]
    print('time rule sign cosine pooled_relative_error top4overlap top4sign top1hit')
    for t in (32,128,512,1024,2048,4096,8192):
        actual = delta(a,'PQ',t)
        for name, pred in [('forecast',delta(f,'PQ',t)),('other',other(actual)),('raw',raw),
                           ('normalized',velocity),('R0',p0[:,R]),
                           *([('repeat',delta(a,r,t))] if t<=2048 else [])]:
            rel = np.sqrt(power(pred-actual).sum()/power(actual).sum())
            report_rel = name in ('forecast','repeat','other')
            ov,ss,hit = top4(pred,actual)
            print(t,name,*np.round([agree(pred,actual).mean(),cosine(pred,actual).mean()],6),
                  round(rel,6) if report_rel else '-', *np.round([ov.mean(),ss.mean(),hit.mean()],6))
            if name=='forecast' and t==128:
                b.line('top4 overlap 128',ov)
                b.line('top4 sign 128',ss)
            if name=='forecast' and t==512:
                b.line('forecast minus normalized 512',agree(pred,actual)-agree(velocity,actual))
        if t<=2048:
            hpred = delta(f,h,t)
            for k,ab in [('H',h),('G',g),*([('S',s),('M',m)] if t<=1024 else [])]:
                y = delta(a,ab,t)
                e = np.sqrt(power(hpred-y).sum()/power(y).sum())
                print(t,'Hfor'+k,*np.round([agree(hpred,y).mean(),cosine(hpred,y).mean(),
                                            e,*[z.mean() for z in top4(hpred,y)]],6))

    print('t tag zeroFrac |Rdiff|_RMS sign Wi R Wo latestR cosineR relRMS_R')
    for t in (32,128,512,1024,2048,4096,8192):
        before = GRID[GRID.index(t)-1]
        for label, truth, pred in [('PQ','PQ','PQ'),('G',g,h),('H',h,h)]:
            if t>2048 and label!='PQ':
                continue
            obs = delta(a,truth,t,slice(None))
            est = delta(f,pred,t,slice(None))
            conf = [agree(obs[:,j],est[:,j]).mean() for j in (slice(4),R,slice(20,None))]
            move = agree(obs[:,R]-delta(a,truth,before),est[:,R]-delta(f,pred,before)).mean()
            print(t,label,*np.round([(obs[:,R]==0).mean(),np.sqrt((obs[:,R]**2).mean()),
                *conf,move,cosine(obs[:,R],est[:,R]).mean(),
                np.sqrt(power(obs[:,R]-est[:,R]).sum()/power(obs[:,R]).sum())],7))
    print('t pair H-,G+,G-,S+,S-,M+,M- R deviation from same-sign H normalized by H split')
    for t in (32,128,512,1024,2048):
        ref = power(delta(a,h,t)).sum()
        vals = []
        for k in ('H-','G+','G-','S+','S-','M+','M-'):
            if GRID.index(t)<a[k].shape[1]:
                y = delta(a,(k,'P' if k[1]=='+' else 'H-'),t)
                vals.append(np.sqrt(power(y).sum()/ref))
        print(t,*np.round(vals,7))
