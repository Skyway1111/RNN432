"""Self-contained view from the committed sufficient statistics."""
import json
from pathlib import Path
import sys

import numpy as np

from exact import orders
from report import Report, ALL, diff
from task import CELLS, LENGTHS, ROOT


def values(path):
    r = Report(path)
    data = {}
    for n in LENGTHS:
        a,b,c = orders(n)[2]
        rho = float(c)/np.sqrt(float(a*b))
        data[n] = [[[rho]*3] for _ in range(3)]
    for term in ('G.pair','128.BC.r','128.NZ.r',
                 diff('512.q.J','512.q.I'),diff('512.q.L','512.q.F')):
        if isinstance(term,str):
            term = {term:1}
        scores = sum(v*r.values(k,ALL,True) for k,v in term.items())
        for n in LENGTHS:
            for j,d in enumerate((None,8,16)):
                mask = [i for i,(width,m) in enumerate(CELLS) if n==m and (d is None or d==width)]
                estimates = scores[:,mask].mean(1)
                data[n][j].append(np.round([estimates[0],*np.quantile(estimates[1:],[.025,.975])],6).tolist())
    return data


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root {color-scheme:light dark}
body {margin:0;color:var(--foreground,CanvasText);font:14px/1.38 var(--font-sans,system-ui)}
header,.row,.legend {display:flex;align-items:center;flex-wrap:wrap;gap:6px 12px}
header {justify-content:space-between}
small,p {color:var(--muted-foreground,GrayText)}
p {margin:4px 0 10px;font-size:13px}
button {background:transparent;color:inherit;border:1px solid var(--border,GrayText);border-radius:6px;font:inherit;padding:4px 9px;cursor:pointer}
button[aria-pressed=true] {background:var(--secondary,ButtonFace);font-weight:650;border-color:var(--foreground,CanvasText)}
h3 {font-size:15px;line-height:1.3;margin:16px 0 4px}
svg {width:100%;display:block;touch-action:pan-y;outline-offset:2px}
svg text {font:11px var(--font-mono,monospace);fill:var(--muted-foreground,GrayText)}
.pair {display:grid;grid-template-columns:1fr 1fr;gap:10px}
.pair figure {margin:0;min-width:0}
.pair figcaption {text-align:center;font-size:12px}
.mark {display:inline-block;width:9px;height:9px;margin-right:4px;border-radius:50%}
.read {font-size:12px;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:3px 12px}
.read div {display:flex;align-items:center;justify-content:space-between}
.read b {font:600 12px var(--font-mono,monospace)}
hr {border:0;border-top:1px solid var(--border,GrayText);margin:16px 0 0}
@media(max-width:460px){.read{grid-template-columns:1fr}h3{font-size:14px}}
</style>
<header><div class="row" id="buttons"></div><small id="n"></small></header>
<h3>Do the two teachers push recurrent weights in the same direction?</h3>
<p>N picks the runner-up. Z always disagrees but preserves each single-input clue. Compare the cosine of their pure pair signals with ordinary training on the two labels.</p>
<svg id="a" height="226" tabindex="0" aria-label="Cosines by sequence length. Arrow keys select length."></svg>
<div class="read" id="ra"></div>
<hr>
<h3>Individual forecasts at five inputs</h3>
<p>Each dot compares the forecast from Adam-scaled initial gradients (horizontal) with the observed cosine (vertical) on 128 fresh starts per width.</p>
<div class="legend"><span><i class="mark" style="background:var(--chart-1,#407bd7)"></i>Correct sign</span><span><i class="mark" style="background:var(--chart-4,#bf7b10)"></i>Missed sign</span><small>Diagonal shows perfect prediction</small></div>
<div class="pair">
<figure><svg id="early" height="165" aria-label="Predicted and measured cosine at 128 updates"></svg><figcaption id="cearly"></figcaption></figure>
<figure><svg id="late" height="165" aria-label="Predicted and measured cosine at 512 updates"></svg><figcaption id="clate"></figcaption></figure>
</div>
<hr>
<h3>Which label swaps move decisions toward Z?</h3>
<p>At 512 updates, compare switching labels at the last versus the first input. Each comparison switches an equal share of labels in expectation.</p>
<svg id="b" height="171" tabindex="0" aria-label="Decision gain in percentage points by sequence length. Arrow keys select length."></svg>
<div class="read" id="rb"></div>
<p>Percentage points on cases where the N and Z networks disagree. Whiskers on the lines show paired 95% intervals over the original 28 starts. Select a length in either line plot.</p>
<script>
const rep=REPEAT;
const data=DATA, ns=Object.keys(data).map(Number), colors=['var(--muted-foreground,#888)','var(--chart-2,#27a083)','var(--chart-1,#407bd7)','var(--chart-4,#bf7b10)','var(--chart-2,#27a083)','var(--chart-1,#407bd7)'];
const names=['Pair labels','Initial pair gradient','Pair training at 128','Full training at 128','All pairs touching the end','Only the end pair'];
const $=id=>document.getElementById(id);
let level=0, focusN=5;
function button(s,j){
 const e=document.createElement('button'); e.textContent=s; e.onclick=()=>{level=j;draw()}; $('buttons').appendChild(e);
}
['Both widths','Width 8','Width 16'].forEach(button);
function plot(id,cols){
 const svg=$(id), w=svg.clientWidth, h=Number(svg.getAttribute('height')), l=39, r=w-16, top=12, bottom=h-32;
 const pct=id==='b', series=(n,j)=>data[n][level][j].map(v=>v*(pct?100:1));
 const vals=ns.flatMap(n=>cols.flatMap(j=>series(n,j)));
 const lo=pct?Math.min(0,Math.floor(Math.min(...vals)/10)*10):-1;
 const hi=pct?Math.max(10,Math.ceil(Math.max(...vals)/10)*10):1;
 const x=n=>l+(r-l)*(n-3)/7, y=v=>bottom-(bottom-top)*(v-lo)/(hi-lo);
 let s='';
 for(let v=lo;v<=hi;v+=pct?10:.5){
   s+='<line x1="'+l+'" y1="'+y(v)+'" x2="'+r+'" y2="'+y(v)+'" stroke="currentColor" opacity="'+(v===0?.43:.13)+'"/>';
   s+='<text text-anchor="end" x="'+(l-6)+'" y="'+(y(v)+4)+'">'+(pct?Number(v.toFixed(1)):v)+'</text>';
 }
 s+='<path d="M'+x(focusN)+' '+top+'V'+bottom+'" stroke="currentColor" opacity=".34" stroke-dasharray="3,3"/>';
 ns.forEach(n=>s+='<text x="'+x(n)+'" y="'+(bottom+16)+'" text-anchor="middle">'+n+'</text>');
 s+='<text x="'+((l+r)/2)+'" y="'+(h-2)+'" text-anchor="middle">Inputs</text>';
 cols.forEach(j=>{
   const path=ns.map(n=>x(n)+','+y(series(n,j)[0])).join(' ');
   s+='<polyline points="'+path+'" stroke="'+colors[j]+'" fill="none" stroke-width="'+(j===2?2.6:1.9)+'" '+(j===0?'stroke-dasharray="4 3"':'')+'/>';
   ns.forEach(n=>{
     const [v,a,b]=series(n,j);
     s+='<path d="M'+x(n)+' '+y(a)+'V'+y(b)+'" stroke="'+colors[j]+'" stroke-width="2.4" opacity=".54"/>';
     s+='<circle cx="'+x(n)+'" cy="'+y(v)+'" r="'+(n===focusN?4.7:2.9)+'" fill="'+colors[j]+'"/>';
   });
 });
 svg.innerHTML=s;
 const format=v=>pct?(v>0?'+':'')+v.toFixed(1)+' pp':v.toFixed(3);
 $('r'+id).innerHTML=cols.map(j=>'<div><span><i class="mark" style="background:'+colors[j]+'"></i>'+names[j]+'</span><b>'+format(series(focusN,j)[0])+'</b></div>').join('');
 svg.onpointermove=svg.onpointerdown=e=>{const v=Math.round((e.clientX-svg.getBoundingClientRect().left-l)/(r-l)*7)+3; setN(v)};
 svg.onkeydown=e=>{if(['ArrowRight','ArrowLeft'].includes(e.key)){e.preventDefault();setN(focusN+(e.key==='ArrowRight'?1:-1))}};
}
function setN(n){n=Math.max(3,Math.min(10,n));if(n!==focusN){focusN=n;draw()}}
function scatter(id,j){
 const svg=$(id),w=svg.clientWidth,h=165,half=Math.min(w-35,h-25)/2,ox=w/2+8,oy=h/2-6;
 const X=x=>ox+half*x,Y=y=>oy-half*y;
 let lines='',hits=0,total=0;
 for(const k of [-1,0,1]){
  lines+='<path d="M'+X(-1)+' '+Y(k)+'H'+X(1)+'M'+X(k)+' '+Y(1)+'V'+Y(-1)+'" stroke="currentColor" opacity="'+(k===0?.38:.14)+'"/>';
  lines+='<text x="'+(X(-1)-4)+'" y="'+(Y(k)+4)+'" text-anchor="end">'+k+'</text><text x="'+X(k)+'" y="'+(Y(-1)+14)+'" text-anchor="middle">'+k+'</text>';
 }
 lines+='<path d="M'+X(-1)+' '+Y(-1)+'L'+X(1)+' '+Y(1)+'" stroke="currentColor" stroke-dasharray="3 2" opacity=".5"/>';
 rep.forEach((rows,width)=>{
   if(level!==0&&level!==width+1)return;
   rows.forEach(row=>{
    const x=row[0],y=row[j];total++;hits+=x*y>0?1:(x*y===0?.5:0);
    lines+='<circle cx="'+X(x)+'" cy="'+Y(y)+'" r="2.4" fill="'+colors[x*y>0?2:3]+'" opacity=".68"/>';
   });
 });
 svg.innerHTML=lines;
 $('c'+id).innerHTML='<strong>'+hits+'/'+total+'</strong> signs at '+(j===1?128:512)+' updates';
}
function draw(){[...$('buttons').children].forEach((e,i)=>e.setAttribute('aria-pressed',i===level)); $('n').textContent=focusN+' inputs';plot('a',[0,1,2,3]);plot('b',[4,5]);scatter('early',1);scatter('late',2)}
window.addEventListener('resize',draw);draw();
</script></html>"""


if __name__=='__main__':
    stats = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'metrics.npz'
    rep = np.load(stats.parent/'individual.npz')['data'][:2,:,[1,3,4]]
    page = PAGE.replace('DATA',json.dumps(values(stats),allow_nan=False,separators=(',',':')))
    print(page.replace('REPEAT',json.dumps(rep.tolist(),allow_nan=False,separators=(',',':'))))
