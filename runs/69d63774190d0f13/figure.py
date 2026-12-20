"""Standalone figure from saved learner-level summaries. Ranges use paired start draws."""
import json
from spec import *

def chart(rep):
    with np.load(HERE/f'transition{rep}.npz') as z:
        high=z['s0']>=100
        a=list(z['arms']).index
        x=z['s'][high,-2][:,[a(k) for k in ('N','H10','H20','both','confident')]]-z['slope'][high,None]
        n=len(x)
        q=np.random.default_rng(START+7931).multinomial(n,np.full(n,1/n),20000)@x/n
        vals=np.column_stack((x.mean(0),np.quantile(q,[.025,.975],axis=0).T))
        return vals.round(3).tolist()

def main():
    with np.load(HERE/'panel131072_0.npz') as z:
        f=z['stats'][z['high'],:2].mean(0)
        labels=[round(100*f[0],1),round(100*f[1],1)]
    page="""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Why the final score keeps falling</title>
<style>
:root{--ink:var(--foreground,#243038);--faint:var(--muted-foreground,#68717b);--hair:var(--border,#d0d5d8);--blue:var(--chart-2,#107675);--gold:var(--chart-4,#c8892a)}
body{margin:0;color:var(--ink);font:14px/1.4 var(--font-sans,system-ui,sans-serif);font-variant-numeric:tabular-nums}
main{max-width:880px;margin:auto}h2,p{margin:0}h2{font-size:17px;letter-spacing:-.02em}
p{font-size:13px;color:var(--faint);margin:4px 0 12px}strong{font-weight:620}
.rate,.labels{display:flex;align-items:center;justify-content:space-between;gap:8px}
.labels{font-size:12px;color:var(--faint);margin-bottom:8px}.tag{display:inline-flex;gap:6px;align-items:center}
.key{width:9px;height:9px;display:inline-block;border-radius:2px}
.rate{font-size:13px;margin-top:10px}
.track{height:12px;display:flex;border-radius:3px;overflow:hidden;margin:5px 0}
.near{background:var(--blue)}.far{background:var(--gold)}.track>div{min-width:2px}
section+section{border-top:1px solid var(--hair);margin-top:20px;padding-top:15px}
.heading{display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px;align-items:center}
.opt{display:inline-flex;gap:2px}button{font:inherit;font-size:12px;background:none;border:1px solid var(--hair);color:var(--ink);padding:4px 9px;cursor:pointer;border-radius:5px}
button[aria-pressed=true]{background:var(--ink);color:var(--background,white);border-color:var(--ink)}
.grid{display:grid;grid-template-columns:minmax(110px,175px) minmax(100px,1fr) 57px;align-items:center;gap:10px;font-size:13px}
.tick{height:29px;position:relative}.tick span{position:absolute;transform:translate(-50%);color:var(--faint);font-size:11px;white-space:nowrap}
.axis{position:relative;height:33px;background:linear-gradient(to right,transparent calc(50% - .5px),var(--ink) calc(50% - .5px),var(--ink) calc(50% + .5px),transparent calc(50% + .5px))}
.axis:before{content:"";position:absolute;inset:50% 0 0;border-top:1px solid var(--hair)}
.axis b{position:absolute;height:3px;border-radius:2px;top:calc(50% - 1px);background:currentColor}
.axis i{position:absolute;top:50%;width:10px;height:10px;background:currentColor;border-radius:50%;transform:translate(-50%,-50%)}
.num{text-align:right;font-weight:650}.note{font-size:12px;margin:12px 0 0}
@media(max-width:490px){.grid{grid-template-columns:115px 1fr 46px;gap:5px;font-size:12px}.rate,.labels{font-size:12px}.axis{height:37px}}
</style></head><body><main>
<section>
<h2>Near ties teach the penalty. Clear records show it.</h2>
<p>In 62 high-slope learners, compare records by how far the last input beat the previous maximum.</p>
<div class="labels"><span class="tag"><i class="key near"></i>Gap up to 0.10</span><span class="tag"><i class="key far"></i>Gap above 0.10</span></div>
<div class="rate"><span>Record gradient on the final readout weight</span><strong>NEARPCT% near</strong></div>
<div class="track"><div class="near" style="width:NEARPCT%"></div><div class="far" style="flex:1"></div></div>
<div class="rate"><span>Squared final-score penalty on records</span><strong>FARPCT% far</strong></div>
<div class="track"><div class="near" style="flex:1"></div><div class="far" style="width:FARPCT%"></div></div>
</section>
<section>
<div class="heading"><h2>What stops the growth?</h2>
<div class="opt" role="group" aria-label="Training batches"><button id="a" aria-pressed="true">First stream</button><button id="b" aria-pressed="false">Repeat</button></div></div>
<p>Mean change in penalty slope over 8,192 updates, with 95% pointwise intervals. Each of 60 high-slope learners in a new cohort trained under all five conditions.</p>
<div class="grid"><span>Gradient change</span><div class="tick"><span style="left:16.67%">−10</span><span style="left:50%">0</span><span style="left:83.33%">+10</span></div><span class="num">Mean</span></div>
<div id="plot" aria-live="polite"></div>
<p class="note">Each edit affects one weight. “Both” includes records and cases where the final slot should win. Clear losses are records where that slot has under 1% predicted probability.</p>
</section></main>
<script>
const values=DATA,labels=["None","10% less on records","20% less on records","10% less on both","Drop clear losses"];
const pos=x=>100*(15+x)/30,fmt=x=>(x>0?"+":"")+x.toFixed(2).replace("-","−");
function paint(k){document.getElementById('a').setAttribute('aria-pressed',k===0);document.getElementById('b').setAttribute('aria-pressed',k===1);
let plot=document.getElementById('plot');plot.replaceChildren();
values[k].forEach(([m,l,h],i)=>{let row=document.createElement('div');row.className='grid';
row.title=labels[i]+' '+fmt(m)+' ['+fmt(l)+', '+fmt(h)+']';
row.innerHTML='<span>'+labels[i]+'</span><div class="axis" role="img" aria-label="'+row.title+'" style="color:'+(l<0&&h>0?'var(--ink)':'var(--blue)')+'"><b style="left:'+pos(l)+'%;width:'+(pos(h)-pos(l))+'%"></b><i style="left:'+pos(m)+'%"></i></div><span class="num">'+fmt(m)+'</span>';plot.append(row);});}
document.getElementById('a').onclick=()=>paint(0);document.getElementById('b').onclick=()=>paint(1);paint(0);
</script></body></html>"""
    page=page.replace('NEARPCT',str(labels[0])).replace('FARPCT',str(labels[1])).replace('DATA',json.dumps([chart(0),chart(1)]))
    (HERE/'figure.html').write_text(page)

if __name__=='__main__':main()
