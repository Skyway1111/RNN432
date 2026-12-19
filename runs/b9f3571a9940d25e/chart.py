"""Plot the paired update-512 estimates from the two registered panels."""
import json
from pathlib import Path
import sys

import numpy as np

from audit import COLUMNS
from core import setup
from report import interval

LABELS = {'H':'Hard labels','E':'Even labels','K':'Hard coin','M':'Entropy match',
          'L':'Linear removed','A':'Teacher only','B':'Model + contrast',
          'X':'Contrast only','O':'Shared odd cue','V':'Odd, no linear','J':'Odd, same RMS','U':'Random sign'}
PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;color:var(--foreground,CanvasText);font:13px/1.36 var(--font-sans,system-ui)}
header{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;margin:5px 0 12px}
select{font:inherit;color:inherit;background:var(--card);border:1px solid var(--border);border-radius:7px;padding:4px 8px}
.grid{display:grid;grid-template-columns:1.13fr repeat(3,minmax(0,1fr));column-gap:12px;align-items:center}
.grid>div{min-width:0;padding:5px 0}
.key{font-weight:600;font-size:12px}
.head{grid-column:1/-1;font-weight:650;color:var(--muted-foreground);border-bottom:1px solid var(--border);margin-top:6px}
.metric{display:flex;gap:5px;align-items:center;font-variant-numeric:tabular-nums;cursor:default}
.track{position:relative;flex:1;height:11px;background:var(--secondary,ButtonFace);border-radius:2px}
.bar{position:absolute;left:0;top:0;bottom:0;border-radius:2px;background:var(--c);opacity:.74}
.line{position:absolute;height:2px;top:5px;background:var(--foreground,CanvasText)}
.value{width:3.6em;text-align:right}
.m1{--c:var(--chart-1,LinkText)}.m2{--c:var(--chart-2,VisitedText)}.m3{--c:var(--chart-3,Highlight)}
.mark{background:var(--c);width:9px;height:9px;border-radius:2px;display:inline-block}
p{color:var(--muted-foreground);font-size:12px;margin:11px 0 4px}
#detail{min-height:19px;color:var(--foreground,CanvasText);border-top:1px solid var(--border);padding-top:6px}
@media(max-width:525px){.grid{column-gap:7px;grid-template-columns:1.35fr repeat(3,minmax(0,1fr))}
body{font-size:12px}.metric{display:block}.track{display:block;height:8px;margin:2px 0}.line{top:3px}
.value{display:block;width:auto;text-align:left}.key{font-size:11px}}
</style></head><body>
<header><strong>Agreement after 512 updates</strong>
<select id="width" aria-label="Hidden width"><option value="both">Both widths</option>
<option value="4">Width 4</option><option value="16">Width 16</option></select></header>
<div class="grid" id="plot"></div>
<p id="detail" aria-live="polite">Select a bar for its paired 95% interval.</p>
<p>Each bar runs from 0 to 100%. Lines show pointwise 95% bootstrap intervals over NSTART starts.
Weight signs give half credit for zeros. Same error conditions on the first network missing
the runner-up. Teacher only removes the model correction. Contrast only also removes the
shared teacher. The hard coin chooses one reflection per training row. At length three the
hard labels are already even. Odd, no linear is an exploratory comparison.VCOUNT</p>
<script>
const data=DATA;
const chart=document.getElementById('plot'), select=document.getElementById('width'),
 detail=document.getElementById('detail');
const metrics=['Weight signs','Same choice','Same error'];
const pct=x=>(x*100).toFixed(1)+'%';
function draw(){
 chart.replaceChildren();
 function cell(t,cls){const c=document.createElement('div'); c.className=cls; c.textContent=t; chart.append(c); return c}
 cell('Training pair','key');
 metrics.forEach((x,i)=>{cell(x,'key m'+(i+1)).insertAdjacentHTML('afterbegin','<i class="mark"></i> ')});
 let prev=0;
 for(const row of data[select.value]){
   if(row.n!==prev){cell('Length '+row.n,'head'); prev=row.n}
   cell(row.label,'');
   row.v.forEach(([v,l,h],i)=>{
     const c=cell('','metric m'+(i+1));
     const msg='Length '+row.n+' · '+row.label+' · '+metrics[i]+' '+pct(v)+' ('+pct(l)+'–'+pct(h)+')';
     c.tabIndex=0;c.setAttribute('aria-label',msg);c.title=msg;
     c.innerHTML='<span class="track"><span class="bar" style="width:'+pct(v)+'"></span>'+
       '<span class="line" style="left:'+pct(l)+';width:'+pct(h-l)+'"></span></span><span class="value">'+pct(v)+'</span>';
     c.onfocus=c.onpointerenter=c.onclick=()=>{detail.textContent=msg};
   })
 }
 detail.textContent='Select a bar for its paired 95% interval.';
}
select.onchange=draw; draw();
</script></body></html>"""


if __name__ == '__main__':
    setup()
    data = dict(np.load(Path(sys.argv[1])))
    count = data['4_3_H'].shape[-1]
    v_count = data['4_3_V'].shape[-1]
    j_count = data['4_3_J'].shape[-1] if '4_3_J' in data else 0
    rows = {}
    for d in (None,4,16):
        block = []
        for n in (3,10):
            for p in ('HOVJUABX' if n==3 else 'HEKMLABXOU'):
                if p=='J' and not j_count:
                    continue
                a = np.mean([data[f'{width}_{n}_{p}'] for width in ((4,16) if d is None else (d,))],0)
                v = [interval(a[COLUMNS.index(k)].mean(0)) for k in ('sall','c','f')]
                block.append(dict(n=n,label=LABELS[p],v=v))
        rows[str(d or 'both')] = block
    note = '' if count==v_count else f' That row uses {v_count} starts.'
    if j_count:
        note += f' Odd, same RMS matches its angular strength on {j_count} starts.'
    page = PAGE.replace('NSTART',str(count)).replace('VCOUNT',note)
    Path(sys.argv[2]).write_text(page.replace('DATA',json.dumps(rows,separators=(',',':'))))
