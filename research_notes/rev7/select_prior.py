"""Pre-period only. Does not open any test prices or S3 outputs for selection."""
from inputs import ROOT,OUT,D,sha,require
from policy7 import *
import json
def main():
    data=pd.read_csv(ROOT/'data/cache/p05_sources/BTCUSDT_1h.csv',index_col=0,parse_dates=True).loc[:'2021-09-30']
    require(data.index.is_monotonic_increasing and data.index.is_unique,'bad prior clock')
    c=data.close.asfreq('h').ffill()
    p=c.loc['2018-05-01':]
    assert p.index[-1]<pd.Timestamp('2021-10-01',tz='UTC')
    plans=envelopes(c,p.index)
    # One-hour delay beyond signal close. Use units and cash, charge fees both sides.
    ids=p.index.get_indexer(plans.index)+1
    w=plans.values
    cash=np.ones(w.shape[1]); units=np.zeros(len(cash)); tr=np.zeros_like(cash)
    price=p.values
    eq=np.empty((len(p),len(cash)))
    for j,i in enumerate(ids):
        if i>=len(p)-1:break
        value=cash+units*price[i]
        newunits=np.minimum(w[j]*value/price[i],units+cash/(price[i]*1.0015))
        change=(newunits-units)*price[i]
        tr+=abs(change)/value
        cash-=change+.0015*abs(change);units=newunits
        eq[i:i+24]=cash[None,:]+price[i:i+24,None]*units[None,:]
    eq[:ids[0]]=1
    eq[-1]-=.0015*price[-1]*units
    r=eq/np.vstack([np.ones_like(cash),eq[:-1]])-1
    rows=[]
    for model,k,t in zip(plans.columns,r.T,tr):
        m=metrics(k)
        rows.append(dict(model=model,score=minimum_ratio(m),turnover=t,**m))
    table=pd.DataFrame(rows).sort_values(['score','turnover'],ascending=[False,True])
    table.to_csv(OUT/'prior.csv',index=False)
    core=table.iloc[0].model
    freeze=dict(chosen=core,n=len(rows),through=str(p.index[-1]),files={name:sha(D/name) for name in ['spec.json','policy7.py','select_prior.py','inputs.py']})
    path=OUT/'selection.json'
    if path.exists():require(json.loads(path.read_text())==freeze,'selection changed')
    else:path.write_text(json.dumps(freeze,indent=2))
    print(table.head(5).round(3).to_string(index=False))
if __name__=='__main__':main()
