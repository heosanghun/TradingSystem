"""Offline rev10. Prior studies and model files are read-only."""
from pathlib import Path
import sys,json,hashlib
P=Path(__file__).resolve().parent
OUT10=P/'results';OUT10.mkdir(exist_ok=True)
sys.path.insert(0,str(P.parent/'rev9'))
from base9 import *
from execution9 import engine9
import distill
torch=kd.torch
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
def check():
    verify()
    m=json.loads((D9/'results/manifest.json').read_text())
    for f,h in m.items():require(sha(D9/f)==h,'rev9 changed '+f)
    require(sha(P/'protocol.json')==json.loads((P/'lock.json').read_text())['protocol'],'protocol changed')
def base(prices,frame):
    return target(prices,frame.index,frame.close*0)
def hourly_features(hist):
    x=kd.features(hist)
    return x.clip(-10,10)
def stat(r):
    return metrics(np.asarray(r,float))
def compounded(r):
    return np.expm1(np.log1p(np.asarray(r)).sum())*100
def daily(x):
    return np.expm1(np.log1p(x).resample('D').sum())
def tail(x):
    z=np.log1p(np.asarray(x,float));n=len(z)
    blocks=np.add.reduceat(z,np.arange(0,n,30))
    pos=blocks.clip(min=0)
    cs=np.r_[0.,z.cumsum()]
    k=int((cs[90:]-cs[:-90]).argmax())
    return dict(top30_share=100*pos.max()/pos.sum() if pos.sum()>0 else 100,
          effective30=pos.sum()**2/(pos@pos) if pos.sum()>0 else 0,
          no30=100*np.expm1(z.sum()-blocks.max()),no90=100*np.expm1(z.sum()-(cs[k+90]-cs[k])),
          best90_start=str(x.index[k]))
def snapshot():
    return dict(protocol=sha(P/'protocol.json'),rev9=sha(D9/'results/manifest.json'),files={f.name:sha(f) for f in P.glob('*.py')})
