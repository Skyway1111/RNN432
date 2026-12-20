"""Retain parent sparse price. Count extra multiplies in dense vector loops separately."""
import os
from pathlib import Path
cache = Path(os.environ["TMPDIR"])
s = (cache/"original/pair.cpp").read_text()
s = s[:s.index('extern "C" void pair')]
s = s.replace('#include "shadow.cpp"', '#include "shadow.cpp"\nstatic thread_local long extra;')
i = s.index('            for(int m=0;m<=K*v.n;m++){')
j = s.index('            e.cost.algebra',i)
s = s[:i]+'''            int n=1+K*v.n, nz=0;
            for(int m=0;m<n;m++) nz+=h.f[m]!=0.;
            e.cost.mac+=D*nz;
            extra+=D*(n-nz);
            for(int i=0;i<D;i++)
                next.h[i].add(e.w.r[i][l],h,v.n);
'''+s[j:]
(cache/"pair.cpp").write_text(s)
s = (cache/"original/shared.cpp").read_text()
i = s.index('            for(int k=0;k<=8*J;k++){')
j = s.index('        }\n        cost.algebra',i)
s = s[:i]+'''            const S &h=v.h[j];
            int nz=0;
            for(int k=0;k<=8*J;k++) nz+=h.f[k]!=0.;
            cost.mac+=T*nz;
            if(!nz) continue;
            extra+=T*(1+8*J-nz);
            for(int i=0;i<T;i++) scores[i].add(b.e.w.o[i][j],h,J);
'''+s[j:]
s = s.replace('        a.solve(z+', '        extra=0; a.solve(z+')
s = s.replace('a.b.e.cost.emit(cost+4*i);','a.b.e.cost.emit(cost+4*i); cost[4*i+3]=extra;')
(cache/"shared.cpp").write_text(s)
