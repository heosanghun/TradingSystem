"""Regression checks for the offline comparison. Run without -O."""
from base import *
from policy import decisions
import evaluate, audit

def main():
    if not __debug__: raise RuntimeError("Assertions must be enabled")
    p=json.loads((OUT/'sharpe.json').read_text())
    assert round(p['rev3']['arithmetic_sr'],2)==.25
    w=execute(np.array([.49,.5,.501,0.,-.501,.499]),A,.5)
    np.testing.assert_array_equal(w,[0,0,.5,.5,-.5,.5])
    x=pd.read_parquet(OUT/'paper_paths.parquet')
    s=pd.read_parquet(OUT/'scores.parquet').query('split=="test"').pivot(index='time',columns='seed',values='z').mean(axis=1)
    close=bars().close
    a=decisions(close,x.index,s)
    np.testing.assert_allclose(a,x.P61_S3_target,rtol=0,atol=1e-9)
    assert np.array_equal(np.round(2*a)/2,np.round(2*x.P61_target.to_numpy())/2)
    assert (np.diff(a,prepend=0)[x.index.hour!=23]==0).all()
    cutoff=x.index[-777]
    altered=close.copy()
    altered.loc[altered.index>cutoff]*=.2
    z=s.copy()
    z.loc[z.index>cutoff]=1.
    changed=decisions(altered,x.index,z)
    np.testing.assert_array_equal(a[x.index<=cutoff],changed[x.index<=cutoff])
    assert (a != changed).any()
    try: decisions(close,x.index,s.shift(1))
    except ValueError: pass
    else: raise AssertionError("NaN not rejected")
    rows=pd.read_csv(OUT/'validation.csv')
    valid=rows[rows.band==.5]
    assert len(valid)==27 and (valid.cash_pct==100).sum()==24
    assert not any(x.filter(regex='_target').isna().any())
    print("PASS. Reconciled signals, dead band, clock, prefix invariance, controls and validation.")
if __name__=='__main__': main()
