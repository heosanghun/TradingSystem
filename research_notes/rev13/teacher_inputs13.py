"""Only frozen chronological HGNN probabilities. Do not access normalized hidden states in the predictor."""
from pathlib import Path
import sys,json,hashlib
D13=Path(__file__).resolve().parent
sys.path.insert(0,str(D13.parent/'rev12'))
from train12 import frozen,distill,V6,check11
import pandas as pd,numpy as np
if __name__=='__main__':
    frozen();check11()
    distill.OUT=D13/'results'
    blocks,source,_=distill.prepare()
    assert source==json.loads((V6/'results/fit.json').read_text())['inputs']
    q=pd.concat([pd.Series(prob,index=x.index) for x,_,prob,_ in blocks])
    assert q.index.is_unique and q.between(0.,1.).all()
    q.to_frame('hg').to_parquet(distill.OUT/'dated.parquet')
    print(len(q),q.index.min(),q.index.max())
