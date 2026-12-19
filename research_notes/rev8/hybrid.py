"""Additional exploratory comparison only. S2 on the slow daily arm, S3 on the rolling arm."""
from common8 import *
from mix import adjusted,envelopes,candidates
from evaluate8 import diagnostics,paired
def goal(prices,idx,pred):
    require(pred.index.equals(idx) and np.isfinite(pred.to_numpy()).all(),'invalid predictions')
    a,b=[pred[[f'S{k}_s{i}' for i in range(3)]].mean(axis=1) for k in [2,3]]
    day=adjusted(envelopes(prices,idx)[['reference']],.5*a).reference.reindex(idx).ffill().fillna(0.)
    rolling=candidates(prices,idx,.5*b).votes12
    return (day+rolling)/2
def main():
    check7()
    prices,sets=market()
    pred=pd.read_parquet(RES/'scores.parquet')
    require(sha(RES/'scores.parquet')==json.loads((RES/'inference.json').read_text())['scores'],'inference')
    rows=[];audit={}
    for period,(f,tape) in sets.items():
        idx=f.index;p=pred.loc[idx]
        w=goal(prices,idx,p)
        cuts=[len(idx)//4,len(idx)//2,int(np.argmax(w))+1,len(idx)-310]
        for cut in cuts:
            short=idx[:cut]
            pd.testing.assert_series_equal(w.loc[short],goal(prices.loc[:short[-1]],short,p.loc[short]),check_exact=True)
        audit[period]={'cuts':cuts}
        for sc in ('base','standard','stress'):
            m,r,log=replay(f,tape,w,sc,record=True,continuous=True)
            lag=(pd.to_datetime(log['fill'],utc=True)-pd.to_datetime(log.signal_hour_open,utc=True)).dt.total_seconds()/60-60
            assert lag.min()>=(5 if sc=='stress' else 1) and lag.max()<=59
            np.testing.assert_allclose(log.cash,1e6-(log.qty*log.price*log.direction+log.fee).cumsum(),atol=1e-6)
            np.testing.assert_allclose(log.balance,(log.qty*log.direction).cumsum(),atol=1e-8)
            rows.append(dict(period=period,scenario=sc,**m,**diagnostics(r,w)))
            if sc=='base':
                ref=pd.read_parquet(RES/f'{period}_returns.parquet').rev7_S3.values
                audit[period]['paired_vs_S3']=paired(r,ref)
                log.to_csv(RES/f'{period}_hybrid_trades.csv',index=False)
                pd.DataFrame({'target':w,'net':r}).to_parquet(RES/f'{period}_hybrid.parquet')
    df=pd.DataFrame(rows)
    df.to_csv(RES/'hybrid.csv',index=False)
    (RES/'hybrid_audit.json').write_text(json.dumps(audit,indent=2))
    print(df[['period','scenario',*SPEC['goal'],'entries','no_best_90d','no_best_entry']].round(5).to_string(index=False))
if __name__=='__main__':main()
