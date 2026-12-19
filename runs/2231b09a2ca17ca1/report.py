"""Regenerate every inference table from the pinned arrays. No GPU or pilot data."""
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parent
parts=[
    ('marginal',''),('small_report',''),('residual_report',''),('three_report',''),
    ('local_report','report'),('edges',''),('tangent','report'),('spacings','report'),
    ('main_report',''),('work','report'),('crossing_report',''),('window_report',''),('window_function','report'),
    ('select_report',''),('routes','report'),('correlation','energy'),
    ('late_report','report'),('release','report'),('delay','report'),('correlation_report','report'),('shuffle','report'),('partner_report',''),('path_check','report')
]

if __name__=='__main__':
    import numpy as np
    chosen=sys.argv[1:]
    assert all(k in dict(parts) for k in chosen)
    for stem,argument in parts:
        if chosen and stem not in chosen:continue
        path=ROOT/(stem+'.py')
        print('\n====',stem,'====')
        sys.argv=[str(path)]+argument.split()
        with np.printoptions():
            runpy.run_path(str(path),run_name='__main__')
