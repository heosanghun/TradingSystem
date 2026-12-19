from pathlib import Path
import json,hashlib,os,pandas as pd
H=Path(__file__).resolve().parent
files=[H/x for x in ['protocol.json','study19.py','analysis19.py']]
files.extend(Path(k) for k in pd.read_csv(H.parent/'rev18/results/loaded.csv').module if 'rev18' not in k)
for x in ['rev17/forward17.py','rev17/lock17.json','rev12/seconds12.py','rev12/results/folds.csv','rev12/results/past_rate.json','rev15/results/training.csv']:
    files.append(H.parent/x)
for p in H.parent.glob('rev*/results/models/*.npz'):files.append(p)
with (H/'freeze.json').open('x') as f:
    json.dump({os.path.relpath(k,H):hashlib.sha256(k.read_bytes()).hexdigest() for k in files},f,indent=2)

