"""Local-only recovery pipeline. By default revalidate saved outputs, no downloads."""
from pathlib import Path
import argparse,os,subprocess,sys
root=Path(__file__).resolve().parent
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    os.chdir(root)
    logs=root/'artifacts/recovery'
    logs.mkdir(exist_ok=True,parents=True)
    stages=['stage_local','recover_spot','fuse_spot','approve_dual','stream_l2','recovery_eval','calibrate_spot','rolling_spot','minute_costs'] if args.full else []
    for stage in stages+['rerun_cross60','recovery_status']:
        name='verify' if stage=='rerun_cross60' else stage
        print(stage,flush=True)
        path=logs/(name+'.log')
        with path.open('wb') as out:
            extra=['--write'] if stage=='recovery_status' and args.full else []
            subprocess.run([sys.executable,'-u',stage+'.py',*extra],stdout=out,stderr=subprocess.STDOUT,
                env={**os.environ,'PYTHONUTF8':'1'},check=True)
        print(path.read_text(encoding='utf8')[-500:],flush=True)
