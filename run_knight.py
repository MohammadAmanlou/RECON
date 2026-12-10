"""Repository-root launcher for the KNIGHT-A integrated workbench."""
import argparse
import os
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
AUDIT=ROOT/'knight_a'/'research_audit_10dec'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify',action='store_true',help='Run the frozen and extension checks plus workbench acceptance tests')
    p.add_argument('--port',type=int,default=8765)
    p.add_argument('--no-browser',action='store_true')
    a=p.parse_args();env=os.environ.copy();env['OPENBLAS_NUM_THREADS']='1'
    if a.verify:
        subprocess.run([sys.executable,'session.py','verify','--previous'],cwd=AUDIT/'uncertainty_v3',env=env,check=True)
        subprocess.run([sys.executable,'-m','unittest','-v','test_workbench'],cwd=AUDIT/'workbench',env=env,check=True)
    else:
        cmd=[sys.executable,str(AUDIT/'workbench'/'server.py'),'--port',str(a.port)]
        if a.no_browser:cmd.append('--no-browser')
        try:subprocess.run(cmd,cwd=ROOT,env=env,check=True)
        except KeyboardInterrupt:pass
if __name__=='__main__':main()
