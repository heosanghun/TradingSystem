from engine13 import *
from imitation13 import fit,T
def main():
    verify()
    folds=pd.read_csv(R/'folds.csv').dropna()
    assert (pd.to_datetime(folds.last_outcome,utc=True)<pd.to_datetime(folds.quarter,utc=True)).all()
    dates=pd.read_csv(R/'teacher_dates.csv')
    assert (pd.to_datetime(dates.last_training_outcome,utc=True)<pd.to_datetime(dates.first_signal,utc=True)).all()
    ix,u=market('paper')
    models,all_folds=fit()
    keys=all_folds.key.values[pd.to_datetime(all_folds.quarter,utc=True).searchsorted(ix,side='right')-1]
    def decide(i,x):
        return (int(models[keys[i],'imitate'].predict(x[None,:])[0]) if keys[i]!='off' else 0),0.,0.
    a=replay(ix,u,decide)
    df=pd.read_parquet(T/'paper_standard_imitation.parquet')
    np.testing.assert_array_equal(df.imitate.values,a['net'])
    q=a['reviews'];orders=a['orders']
    q=q.loc[q.action==2]
    rows=[]
    for j in q['index']:
        for i in range(j,min(j+25,len(ix)-1)):
            weight=a['balances'][i,1]*u['spot'][i]/a['balances'][i,3]
            placed=orders[(orders.hour==i+1)&(orders.leg=='btc')]
            rows.append(dict(decision=ix[j],signal=ix[i],weight=weight,base=u['archived'][i],target=a['target'][i],abs_delta=abs(weight-a['target'][i]),sold_btc=placed[placed.side==-1].qty.sum()))
        np.testing.assert_array_equal(a['target'][j:j+6],u['archived'][j:j+6])
    d=pd.DataFrame(rows);d.to_csv(T/'execution_trace.csv',index=False)
    print(d.loc[d.sold_btc>0].to_string(index=False))
    # Verify timing in isolation as well as when the controller is cancelled by a parent exit.
    j=int(a['reviews']['index'].iloc[0])
    def schedule(i,x):return (2 if i==j else 0),0,0
    b=replay(ix,u,schedule);end=j+24
    np.testing.assert_array_equal(b['target'][:j+6],u['archived'][:j+6])
    np.testing.assert_allclose(b['target'][j+6:end],.8*u['archived'][j+6:end])
    assert b['target'][end]==u['archived'][end]
    changed=dict(u);changed['archived']=u['archived'].copy();changed['archived'][j+3]=0.
    c=replay(ix,changed,schedule)
    np.testing.assert_array_equal(c['target'],changed['archived'])
    assert len(json.loads((R/'cuts.json').read_text()))==18
    for p in HERE.glob('*.py'):compile(p.read_text(encoding='utf8'),p.name,'exec')
    hashes={p.relative_to(HERE).as_posix():sha(p) for p in HERE.rglob('*') if p.is_file() and p.name!='manifest.json' and '__pycache__' not in p.parts}
    (R/'manifest.json').write_text(json.dumps(hashes,indent=1))
    print('verified',len(hashes))
if __name__=='__main__':main()
