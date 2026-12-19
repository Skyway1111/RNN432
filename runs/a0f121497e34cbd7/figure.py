"""Small standalone inspection of the three primary assays."""
import json
from report import *
from recovery import metrics
from onset import predictions,matches


def curves(x):
    return [interval(mean(y)).round(7).tolist() for y in x.T]


def content():
    z = data(HERE/'natural.npz')
    hit = matches(predictions(native_array().astype(float)),z)
    gains = [curves(hit[k]) for k in ('cp','pulse','largest','raw')]
    outcomes = [data(HERE/f'return{g}.npz') for g in [0,2]]
    assert [tuple(q['arms']) for q in outcomes]==[('N','J','K'),('N','zJ','zK')]
    a,b = map(metrics,outcomes)
    late = [curves(x) for x in (a['switched'],b['switched'],a['answers'])]
    t = data(HERE/f'terminal{END}.npz')
    keys = ['maximum','parity','pulse','binary','mid','fit','two']
    choices = [[interval(agreement(t,k,v)).round(7).tolist() for k in keys] for v in (False,True)]
    return [dict(xs=GRID,ys=gains,labels=['Receiver from pulse','Sender from pulse','Receiver from largest input weight','Sender from largest recurrent weight'],
                 note='Each curve predicts the final identity from weights at the selected update. The receiver best tracks positive record increments. Both sender rules know that receiver and try to identify its connection most sensitive to the prefix maximum.'),
            dict(xs=[STOP,*RETURN],ys=late,labels=['Different sender after withholding','Different sender after random signs','Different answers after withholding'],
                 note='Each pair differs in which of two incoming weights was treated. The treatment ended at 65,536 updates. All later inputs were shared within each pair. Random signs match the size of each withheld update.'),
            dict(xs=['Maximum','Parity','One pulse','Equal pair','Midpoint','Fitted','Two leaders'],ys=choices,labels=['All answers','Identical wrong answer given an error'],
                 note='At each of ten steps, replace one gate’s threshold and let all other units run. The fitted rule uses separate Gaussian inputs. Exact two-leader replay keeps the strongest two positive prefix values at their original positions.')]


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;font:14px/1.4 var(--font-sans,system-ui);color:var(--foreground,#202124)}
nav{display:flex;gap:4px;border-bottom:1px solid var(--border,#ccc);margin:0 0 12px}
button{cursor:pointer;color:inherit;font:inherit;min-width:0;padding:7px 11px;background:none;border:none;border-bottom:2px solid transparent}
button[aria-pressed=true]{font-weight:650;border-color:var(--primary,currentColor)}button:focus-visible{outline:2px solid var(--ring,currentColor)}
#age{font-variant-numeric:tabular-nums;font-size:15px;font-weight:650}#axis{display:flex;gap:14px;align-items:center;justify-content:space-between}
input{min-width:50px;flex:1;max-width:46%;accent-color:var(--primary,#4164a8)}
svg{width:100%;height:220px;display:block;touch-action:pan-y}svg text{font:11px var(--font-sans,system-ui);fill:currentColor}
.legend{display:grid;align-items:baseline;grid-template-columns:9px 1fr auto auto;gap:2px 8px;font-variant-numeric:tabular-nums}
.legend span{width:9px;height:9px;border-radius:50%}.legend b{text-align:right}.muted,small{color:var(--muted-foreground,#686b73);font-size:12px}p{margin:10px 0 3px}
.legend .alt{height:0;border-radius:0;border-bottom:2px dashed currentColor;align-self:center}
@media(max-width:465px){button{font-size:12px;padding:7px 5px}.legend{font-size:12px;gap:2px 5px}small{font-size:11px}#age{font-size:14px}}
</style></head><body>
<nav aria-label="Assay"><button type="button">Specialization</button><button type="button">After release</button><button type="button">Gate substitutions</button></nav>
<div id="axis"><div id="age"></div><input id="pick" type="range" min="0" aria-label="Checkpoint or substitution"></div>
<svg role="img" aria-label="Comparison of paired fractions over the selected checkpoints"></svg>
<div class="legend" aria-live="polite"></div><p id="note"></p><div class="muted">192 independent starts · brackets show pointwise 95% paired bootstrap intervals</div>
<script>
const data=__DATA__, S=document.querySelector("svg"), slider=document.querySelector("#pick"), legend=document.querySelector(".legend"), tabs=[...document.querySelectorAll("button")];
const color=['var(--chart-1,#09699F)','var(--chart-2,#B44127)','var(--chart-4,#548459)','var(--chart-5,#7850A8)'];
let mode=0,points=[];
const pct=x=>(100*x).toFixed(1)+'%';
function draw(){
 const d=data[mode], k=+slider.value,w=Math.max(280,S.getBoundingClientRect().width), left=mode===2?52:41,end=w-21,top=16,bottom=194;
 const q=mode===2, max=mode===1 ? 0.6 : 1, axis=q?d.xs.map((_,i)=>i):d.xs.map(x=>Math.log2(x||64)),first=axis[0],last=axis.at(-1);
 const px=x=>left+(end-left)*(x-first)/(last-first),py=y=>bottom-(bottom-top)*y/max;
 points=axis.map(px);
 const line=(x,y,u,v,c,width=1)=>'<path d="M'+x+' '+y+' L'+u+' '+v+'" stroke="'+c+'" stroke-width="'+width+'" fill="none"/>';
 const text=(x,y,t,anchor='middle')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+t+'</text>';
 let plot='';
 for(let n=0;n<=Math.round(max*5);n++){let y=py(n*.2);plot+=line(left,y,end,y,'var(--border,#ddd)')+text(left-(q?19:7),y+4,n*20+'%','end')}
 if(q){
   const titles=['Max','Parity','Pulse','Pair','Mid','Fit','Two'];
   axis.forEach((_,i)=>plot+=text(points[i],212,titles[i]));
 }else{
   const ticks=mode===1?[16,17,18,19,20]:w<450?[6,10,13,16,20]:[6,8,10,12,14,16,18,20];
   for(const u of ticks)plot+=text(px(u),212,u===6?'Init':u===20?'1M':u<10?2**u:(2**u/1024)+'k');
 }
 plot+=line(points[k],top,points[k],bottom,'var(--muted-foreground,#888)');
 d.ys.forEach((series,i)=>{
   const c=color[i],loc=t=>points[t]+(q?(i-.5)*12:0),alt=mode===0&&i>1;
   if(!q)plot+='<polyline points="'+series.map((a,t)=>loc(t)+','+py(a[0])).join(' ')+'" stroke="'+c+'" stroke-width="'+(alt?1.7:2.2)+'" stroke-dasharray="'+(alt?'5 3':'none')+'" stroke-linejoin="round" fill="none"/>';
   series.forEach(([p,lo,hi],t)=>{
     const x=loc(t); if(q)plot+=line(x,py(0),x,py(p),c,8);
     if(k===t||q)plot+=line(x,py(lo),x,py(hi),c,2)+line(x-4,py(lo),x+4,py(lo),c)+line(x-4,py(hi),x+4,py(hi),c);
     if(!q&&(k===t||(!alt&&(!t||x-points[t-1]>6))))plot+='<circle cx="'+x+'" cy="'+py(p)+'" r="'+(k===t?4:2.3)+'" fill="'+c+'"/>';
   });
 });
 S.innerHTML=plot;
 document.querySelector('#age').textContent=q?d.xs[k]:d.xs[k].toLocaleString('en-US')+' updates';
 slider.setAttribute('aria-valuetext',document.querySelector('#age').textContent);
 legend.innerHTML=d.labels.map((label,i)=>{const [p,lo,hi]=d.ys[i][k];const dot=mode===0&&i>1?'class="alt" style="color:':'style="background:';return '<span '+dot+color[i]+'"></span><div>'+label+'</div><b>'+pct(p)+'</b><small>['+(lo*100).toFixed(1)+', '+(hi*100).toFixed(1)+']</small>'}).join('');
 document.querySelector('#note').textContent=d.note;
}
function select(i){mode=i;tabs.forEach((b,t)=>b.setAttribute('aria-pressed',i===t));slider.max=data[i].xs.length-1;slider.value=i===0?data[i].xs.indexOf(4096):slider.max;draw()}
tabs.forEach((b,i)=>b.addEventListener('click',()=>select(i)));
slider.oninput=draw;
S.onpointerdown=e=>{const x=e.clientX-S.getBoundingClientRect().left;slider.value=points.reduce((a,v,i)=>Math.abs(v-x)<Math.abs(points[a]-x)?i:a,0);draw()};
select(0);window.addEventListener("resize",draw);
</script></body></html>"""


if __name__=='__main__':
    html = PAGE.replace('__DATA__',json.dumps(content(),separators=(',',':')))
    path = HERE/'figure.html'
    if path.exists() and 'write' not in sys.argv:
        assert html==path.read_text()
    else:
        path.write_text(html)
    print('chart',path.name,len(html),'bytes')
