"""Frozen primary test only. Historical development arrays are never used for this test."""
from pathlib import Path
import json, hashlib, os
if __name__ == "__main__":
    os.environ.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")
import numpy as np
import pandas as pd
from teacher import NODES,fit_predict
from timeline import targets,H
from audit import interval

START=pd.Timestamp('2026-01-01',tz='UTC')
VAL=pd.Timestamp('2026-10-01',tz='UTC')
TEST=pd.Timestamp('2027-01-01',tz='UTC')
END=pd.Timestamp('2027-04-01',tz='UTC')

def boundaries(index):
    return [np.flatnonzero((index>=a)&(index+2*H<b)) for a,b in [(START,VAL),(VAL,TEST),(TEST,END)]]

def primary(data):
    clock=pd.date_range(pd.Timestamp('2025-11-01',tz='UTC'),END,freq='h',inclusive='left')
    for k in NODES:
        if not data[k].index.equals(clock):
            raise ValueError('incomplete UTC coverage: '+k)
    d=data['btc']
    price=pd.DataFrame({s:data[s].close for s in NODES})
    if (price<=0).any().any() or (d.open<=0).any() or (d.volume<0).any() or (d.high<d.low).any():
        raise ValueError('invalid prices or volumes')
    r=price.pct_change(fill_method=None)
    x=pd.concat([r,r.rolling(6).sum(),r.rolling(24).std(),(d.high-d.low)/d.close,np.log1p(d.volume).diff()],axis=1)
    y=(-targets(d)).clip(lower=0)
    tr,va,te=boundaries(clock)
    if not np.isfinite(x.iloc[np.r_[tr,va,te]]).all().all() or not np.isfinite(y.iloc[np.r_[tr,va,te]]).all():
        raise ValueError('non-finite data')
    p,depth,_=fit_predict('XGB_raw',x.to_numpy(),y.to_numpy(),tr,va,te)
    result=pd.DataFrame(dict(loss=y.iloc[te],prediction=np.maximum(p,0),baseline=y.iloc[tr].mean()))
    diff=1e4*(abs(result.prediction-result.loss)-abs(result.baseline-result.loss))
    diff.index=diff.index.floor('7D')
    avg,lo,hi=interval(diff)
    return result,dict(n=len(te),depth=depth,delta_bp=avg,lo=lo,hi=hi,improved=bool(hi<0))

def validate_protocol():
    root=Path(__file__).resolve().parent
    protocol=json.loads((root/"prospective_protocol.json").read_text(encoding="utf8"))
    for name,digest in protocol["sha256"].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise ValueError("Protocol source changed: "+name)
    if protocol["environment"] != {"OMP_NUM_THREADS":"4","OPENBLAS_NUM_THREADS":"1"}:
        raise ValueError("Unexpected thread configuration")
    if protocol["train_start"]!=str(START) or protocol["validation_start"]!=str(VAL):
        raise ValueError("Training boundaries changed")
    if protocol["nodes"]!=NODES or protocol["test_start"]!=str(TEST) or protocol["end_exclusive"]!=str(END):
        raise ValueError("Protocol changed")


def run():
    if pd.Timestamp.now(tz='UTC')<END:
        print('PENDING: evaluation period has not ended. No data opened.')
        return
    validate_protocol()
    root=Path('data/prospective')
    out=Path('artifacts/prospective')
    if out.exists():raise FileExistsError('primary record already created')
    meta=json.loads((root/'provenance.json').read_text(encoding='utf8'))
    if meta.get('previously_unseen') is not True or not meta.get('custodian') or not meta.get('source'):
        raise ValueError('independent provenance missing')
    # Only the evaluation window is required to be unseen. Development overlap is disclosed.
    if not meta.get("test_access_log") or meta.get("unseen_interval")!=[str(TEST),str(END)]:
        raise ValueError("Missing test-period access history or incorrect scope")
    data={}
    for k in NODES:
        path=root/(k+'.parquet')
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=meta['sha256'][k]:
                raise ValueError('input checksum failed: '+k)
        data[k]=pd.read_parquet(path)
    pred,summary=primary(data)
    out.mkdir()
    pred.to_csv(out/'risk.csv',index_label='utc')
    (out/'decision.json').write_text(json.dumps(dict(summary=summary,source=meta),indent=2),encoding='utf8')
    print(summary)
if __name__=='__main__':run()
