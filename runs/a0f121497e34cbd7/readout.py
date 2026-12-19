"""Full tabulation from committed start-level summaries, without any new training."""
from pathlib import Path
import runpy
import sys

if __name__=='__main__':
    root = Path(__file__).resolve().parent
    for module in ('report','report repeat','growth','onset','acute','credit','recovery','compensate','rescue',
                   'dose','access','audit_repair','nullspace','omitted','filter','interval','partners','future_report','forecast','window'):
        name,*opts = module.split()
        script = str(root/(name+'.py'))
        sys.argv = [script,*(opts or ['report'])]
        print('\n==',module,'==')
        runpy.run_path(script,run_name='__main__')
