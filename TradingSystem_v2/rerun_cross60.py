"""Reproduce the extended v2 experiments from local archives. No network, no execution API."""
from pathlib import Path
import subprocess,os,sys,shutil
ROOT=Path(__file__).resolve().parent

def run(*cmd):
    print('RUN',*cmd,flush=True)
    subprocess.run([sys.executable,'-u',*cmd],cwd=ROOT,check=True)

if __name__=='__main__':
    os.chdir(ROOT)
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='3',V2_ROLLOUTS='2',
                      HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    if sys.argv[1:]==['--full']:
        run('import_fx.py')
        run('trade_import.py','new','daily','old')
        run('cross_verify.py')
        run('cross60.py')
        run('mixed60.py')
        run('book_minute_eval.py')
        run('-c','import os,local_history; from mixed60 import MIX; from trade_import import OUT; os.chdir(MIX); local_history.main(OUT)')
    elif sys.argv[1:]:
        raise SystemExit('Usage: rerun_cross60.py [--full]')
    run('verify.py','--inputs')
    run('-c','import verify;from cross60 import RUN; from mixed60 import MIX; verify.ROOT=RUN;verify.check(); verify.ROOT=MIX;verify.check()')
    run('check_cross_run.py', *(['--write'] if sys.argv[1:]==['--full'] else []))
    run('-m','pytest','-q','-o','addopts=','tests')
