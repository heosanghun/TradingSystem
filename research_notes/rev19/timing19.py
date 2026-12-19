"""Verify actual review records using lagged dates and source fit manifests."""
import offline
from analysis19 import *
R=H/'results';D=H.parent
tr=pd.read_csv(D/'rev15/results/training.csv')
tr['latest']=pd.to_datetime(tr.latest,utc=True)
fold=pd.read_csv(D/'rev14/results/folds.csv')
fold['cut']=pd.to_datetime(fold.cut,utc=True)
assert fold.cut.is_monotonic_increasing
out=[]
for n in cfg['historical_only']:
    for m in cfg['costs']:
        for k in ['kd','hard']:
            q=D/'rev17/results'/n;file=q/f'{m}_{k}_review.csv'
            a=pd.read_csv(q/f'{m}_{k}_fills.csv')
            cutoff=pd.to_datetime(a.signal_cutoff,utc=True)
            submit=cutoff+pd.to_timedelta(a.minute,unit='min')
            settled=pd.to_datetime(a.settled_at,utc=True)
            assert ((cutoff<submit)&(submit<settled)).all()
            assert (a.minute>=(1 if m=='standard' else 5)).all()
            np.testing.assert_allclose(a.fee,a.qty*(.001*a.price+.0005*a.future),atol=1e-7,rtol=0)
            r=[];gap=np.nan;trims=0
            if file.exists():
                r=pd.read_csv(file)
                dec=pd.to_datetime(r.decision,utc=True)
                ts=dec-pd.Timedelta(hours=1)
                j=fold.cut.searchsorted(ts,side='right')-1
                assert (j>=0).all()
                np.testing.assert_array_equal(fold.key.values[j],r.key)
                active=r.key!='off'
                latest=r.key.map(tr.groupby('model').latest.max())
                assert latest[active].notna().all() and (latest[active]<=ts[active]).all()
                gap=((dec-latest).dt.total_seconds()/3600).min()
                trims=int(r.exec_sale.sum())
                for col in ['first_submit','first_fill']:
                    if col in r:
                        v=pd.to_datetime(r[col],utc=True);assert ((v>dec)|v.isna()).all()
            out.append([n,m,k,len(a),a.fee.sum(),a.slippage.sum(),len(r),trims,gap,a.minute.min()])
o=pd.DataFrame(out,columns='sample cost arm fills fees impact reviews trims min_label_gap_hours min_submit_delay_min'.split())
print(o.query("cost=='standard'").round(2).to_string(index=False))
o.to_csv(R/'timing.csv',index=False)

