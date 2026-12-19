from stream import *
from tempfile import TemporaryDirectory

def must_block(fn):
    try:fn()
    except (ValueError,FileExistsError):return
    raise AssertionError("invalid input accepted")
def main():
    torch.set_num_threads(2)
    meta=json.loads((OUT/'fit.json').read_text())
    must(len(meta['models'])==18 and all(sha(MODELS/k)==v for k,v in meta['models'].items()),'Model digest')
    must(meta['protocol']==sha(D/'protocol.json'),'Plan hash')
    must(all(sha(RUN/k)==v for k,v in meta['inputs'].items()),'Source mismatch')
    b,later,prices=get_data()
    cut=meta['threshold']
    a=archive()
    mins=pd.read_parquet(ROOT/'TradingSystem_v2/data/trades_2026/minutes.parquet').loc[FIRST:]
    daily_close=mins.close.resample('h').last()
    np.testing.assert_allclose(a.loc[daily_close.index].close,daily_close,rtol=0,atol=1e-8)
    np.testing.assert_allclose(a.loc[daily_close.index].volume,mins.qty.resample('h').sum(),atol=1e-7)
    x,joined=inputs(a,cut)
    times=later.index[later.index.hour==23]
    prior=design(pd.concat([b[COLS],later[COLS]]),cut)
    old=pd.read_csv(OUT/'replay/daily.csv',index_col=0)
    probs=predict(prior.loc[times])
    np.testing.assert_allclose(probs.values[:-1],old[ARMS].values,rtol=0,atol=1e-7)
    for t in [times[300],times[-9],a.index[-40]]:
        part=pd.concat([later[COLS],a[COLS]]).loc[:t]
        live=predict(design(part,cut).tail(1))
        np.testing.assert_allclose(live,predict(x.loc[[t]]),rtol=0,atol=1e-6)
    # Timing sensitivity: same 23:00 input cutoff as prospective forecasts.
    p=predict(prior.loc[times-H]);p.index=times
    evaluate(prices,later,p,cut,OUT/'lagged')
    df=a.loc['2026-12-12':]
    when=df.index[df.index.hour==23]
    t=predict(x.loc[when-H]);t.index=when
    y=target(df).loc[when].dropna()
    snapshot={'closed_hours':len(a),'overlap':len(daily_close),'extra_hours':len(df),'mature_examples':len(y),
              'events':int((y>=cut).sum()),'last_open':str(a.index[-1]),'active_hours':int((reference(joined,df.index)>0).sum())}
    # Simulation in a temporary directory, never the real forecast ledger.
    with TemporaryDirectory() as td:
        tmp=Path(td)
        sample=a.iloc[:72].copy()
        sample.index=pd.date_range(START,periods=len(sample),freq='h')
        sample=sample.iloc[:23]
        now=START+23*H+pd.Timedelta(minutes=25)
        fake=t.iloc[0].to_dict()
        def put(at):record(tmp,sample,sample,START,fake,at,'SIM')
        must_block(lambda:put(START+DAY));must_block(lambda:put(START+22*H))
        put(now);must_block(lambda:put(now))
        must(len(read_book(tmp,sample,'SIM'))==1,'No simulated forecast')
        must_block(lambda:read_book(tmp,sample,'edited'))
        revised=sample.copy();revised.iloc[0,0]+=1
        must_block(lambda:read_book(tmp,revised,'SIM'))
        must_block(lambda:checkbars(a.drop(a.index[5])))
        must_block(lambda:checkbars(pd.concat([a,a.iloc[[-1]]])))
        invalid=a.copy();invalid.iloc[7,2]=-1
        must_block(lambda:checkbars(invalid))
    print('verified',snapshot)
    (OUT/'checks.json').write_text(json.dumps(snapshot,indent=2))
    if not LOCK.exists():
        with LOCK.open('x') as fp:json.dump(dict(hashes=files(),threshold=cut,utc_created=str(pd.Timestamp.now('UTC')),
            forecast='Daily UTC 23:00 to 23:59. Use features through candle opened at 22:00. Score the subsequent UTC day from the day-end reference close. Require 364/364 without backfill.'),fp,indent=2)
    verify()
if __name__=='__main__':main()
