"""Executed jobs, including pilots and failures. GPU entries charge lock wall, not kernel events."""
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
src=here/'.cache' if len(sys.argv)==1 else here
files=['cpu','driver','gpu']
for f in files:
    if not (src/f).exists(): continue
    rows=[s.split() for s in (src/f).read_text().splitlines() if s and not s.startswith('Command ')]
    if f=='gpu':
        used=sum(int(r[1]) for r in rows)/1000
        print(f,'jobs',len(rows),'seconds',round(used,3),'remain',round(7200-used,3))
    else:
        used=sum(float(r[1])+float(r[2]) for r in rows)
        print(f,'jobs',len(rows),'CPU',round(used,2),'max RSS MiB',round(max(float(r[4]) for r in rows)/1024,2),
              'remaining CPU-only' if f=='cpu' else 'included in GPU wall',round(4500-used,2) if f=='cpu' else '')
