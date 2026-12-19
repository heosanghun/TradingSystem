"""Offline-only BTC risk study. Does not contain any exchange account functions."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
D=Path(__file__).resolve().parent
V5=D.parent/'rev5'
sys.path.insert(0,str(V5))
from shared import get_data,reference,score,split_folds,CFG,RUN,REV,PREV,ROOT,sha
from train import features
P=json.loads((D/'protocol.json').read_text())
S=P['student']
ARMS=P['arms']
COLS=['open','high','low','close','volume']
OUT=D/'results'
OUT.mkdir(exist_ok=True)
MODELS=D/'models'
START=pd.Timestamp(P['prospective_start_utc'],tz='UTC')
END=pd.Timestamp(P['prospective_stop_exclusive_utc'],tz='UTC')
def must(condition,msg):
    if not condition: raise ValueError(msg)
def target(frame):
    # The final 24 rows remain missing. Never manufacture future labels.
    return (1-frame.low.rolling(24).min().shift(-24)/frame.close).clip(lower=0)
def design(frame,threshold):
    a=features(frame)
    a['drop_threshold']=threshold
    return a
def network(d):
    h=S['width']
    return nn.ModuleDict({'core':nn.Sequential(nn.Linear(d,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU()),'risk':nn.Linear(h,1)})
def scale(x,mu,sd):
    u=(x-mu)/sd
    must(np.isfinite(u).all(),'Non-finite features')
    return torch.tensor(np.clip(u,-5,5),dtype=torch.float32)
@torch.inference_mode()
def predict(x):
    results={}
    for arm in ARMS:
        vals=[]
        for seed in S['seeds']:
            ck=torch.load(MODELS/f'{arm}_{seed}.pt',map_location='cpu',weights_only=True)
            must(ck['features']==list(x.columns),'Different feature schema')
            X=scale(x.to_numpy(),ck['mu'].numpy(),ck['sd'].numpy())
            model=network(X.shape[1]); model.load_state_dict(ck['state']); model.eval()
            logits=model['risk'](model['core'](X)).flatten()
            vals.append(logits.sigmoid().numpy())
        results[arm]=np.mean(vals,axis=0,dtype=np.float64)
    return pd.DataFrame(results,index=x.index)
def checkbars(df):
    must(len(df)>0 and str(df.index.tz)=='UTC' and df.index.equals(pd.date_range(df.index[0],df.index[-1],freq='h')),'UTC clock or sequence')
    must(df.index[0]==df.index[0].floor('h'),'Off-grid candles')
    a=df[COLS]
    must(np.isfinite(a.values).all() and (a>0).all().all(),'Missing or nonpositive values')
    must((a.high>=a[['open','low','close']].max(axis=1)).all() and (a.low<=a[['open','close']].min(axis=1)).all(),'Bad range')
def strategy(prices,df,prob):
    base=reference(prices,df.index)
    times=df.index[df.index.hour==23]
    must(prob.index.equals(times) and np.isfinite(prob.values).all() and ((prob>=0)&(prob<=1)).all().all(),'Unaligned risk')
    for name in ['fixed','BH']+ARMS:
        if name=='fixed':w=base
        elif name=='BH':w=np.ones(len(df))
        else:w=base*(1-prob[name].reindex(df.index).ffill().fillna(0).to_numpy())
        yield name,w
