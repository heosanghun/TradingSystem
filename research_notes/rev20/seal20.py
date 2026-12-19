from pathlib import Path
import json
from collect20 import H,sha
files=['protocol.json','student20.py','run20.py','basis20.py','cost20.py','stats20.py','forward20.py','collect20.py','cycle20.py','results/students.npz','results/training.csv','results/teachers.csv','results/labels.npz','results/teacher_predictions.npz','../rev19/offline.py','../rev19/freeze.json','../rev17/lock17.json','../rev14/results/folds.csv','../rev12/seconds12.py','../rev8/holdout.py']
files.extend('public/'+p.name for p in sorted((H/'public').glob('spot-*.zip')))
with (H/'lock.json').open('x') as f:json.dump({p:sha(H/p) for p in files},f,indent=2)
print('frozen',len(files),sha(H/'lock.json'))

