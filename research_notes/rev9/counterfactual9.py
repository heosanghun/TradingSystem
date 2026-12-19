"""Retrospective deletion tests only. Not an executable method of picking dates."""
from execution9 import *
def main():
    verify()
    prices,sets=market()
    report=pd.read_csv(R/'portfolio.csv')
    rows=[]
    for period,(frame,tape) in sets.items():
        idx=frame.index
        signals=pd.read_parquet(R/f'{period}_weights.parquet')
        for key in ['rev8','primary']:
            w=signals[key]
            for mode in ('standard','base','stress'):
                sel=report[(report.model==key)&(report.period==period)&(report.engine=='lag')&(report.cost==mode)].iloc[0]
                groups=pd.read_csv(R/f'{period}_lag_{mode}_{key}_clusters.csv')
                best=groups.loc[groups.gain_pct.idxmax()]
                for case,start,end in [('remove_winner',best.start,best.end),('remove_90d',sel.start90,sel.end90)]:
                    start,end=pd.Timestamp(start),pd.Timestamp(end)
                    u=w.copy()
                    # Zero from the decision immediately BEFORE the deleted window. Allow new targets only after it.
                    u.loc[start-pd.Timedelta(hours=1):end-pd.Timedelta(hours=1)]=0.
                    r,g,log,costs=engine9(frame,tape,u,mode)
                    rows.append(dict(period=period,model=key,mode=mode,case=case,start=start,end=end,**metrics(r),**costs))
        # Verify future tape cannot affect past order sizes or earlier ledger.
        w=signals.rev8
        r,_,ledger,_=engine9(frame,tape,w,'standard')
        n=len(idx)//2
        edit=tape.copy()
        edit[n:,:,1]*=.98
        edited,_,later,_=engine9(frame,edit,w,'standard')
        np.testing.assert_array_equal(r[:n],edited[:n])
        pd.testing.assert_frame_equal(ledger[ledger.minute<idx[n]],later[later.minute<idx[n]],check_exact=True)
        row=ledger.iloc[0];i=idx.get_loc(row.signal_open)+1;j=row.minute.minute
        edit=tape.copy();edit[i,j,1]*=1.0001
        _,_,changed,_=engine9(frame,edit,w,'standard')
        assert changed.iloc[0].minute==row.minute and changed.iloc[0].requested==row.requested
        assert changed.iloc[0].price!=row.price
    t=pd.DataFrame(rows);t.to_csv(R/'deletions.csv',index=False)
    print(t.query("mode=='standard'")[['period','model','case','cum_return_pct','sharpe','mdd_pct']].round(4).to_string(index=False))
if __name__=='__main__':main()
