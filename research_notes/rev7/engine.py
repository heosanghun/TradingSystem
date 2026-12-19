"""Cash and inventory engine. Market data seen after a decision are fill evidence only."""
from inputs import *
from policy7 import metrics
import math
T0=int(pd.Timestamp('2022-07-08 14:00',tz='UTC').timestamp())
T1=int(pd.Timestamp('2023-03-22',tz='UTC').timestamp())
def fee_at(second,scenario):
    return 0. if scenario=='base' and T0<=second<T1 else .001

def replay(frame,tape,targets,scenario='base',band=.05,record=False,early=None,continuous=False):
    require(targets.index.equals(frame.index if continuous else frame.index[frame.index.hour==23]) and len(tape)==len(frame),'alignment')
    require(np.isfinite(targets).all() and targets.min()>=0 and targets.max()<=1,'unfunded target')
    require(scenario in ['base','standard','stress'],'unknown fee mode')
    lag,cap,rate,impact=(5,25000.,.025,.0006) if scenario=='stress' else (1,50000.,.05,.0003)
    close=frame.close.to_numpy()
    seconds=frame.index.as_unit('ns').asi8//10**9
    schedule=list(zip(frame.index.get_indexer(targets.index[:-1])+1,targets.to_numpy()[:-1]))
    if continuous:
        # One order at most per closed hourly signal; last hour reserved for liquidation.
        schedule=[(i,t) for i,t in schedule if i<len(frame)-1 ]
    if early is not None:
        require(early.index.equals(frame.index) and early.dtype==bool, 'extra exit clock')
        # Only exit after an observed close. No re-entry until the P61 episode has reset.
        mapping=dict(schedule)
        for i in 1+np.flatnonzero(early.to_numpy()):
            if i<len(frame)-1: mapping[i]=0.
        schedule=sorted(mapping.items())
    # Liquidate in last hour; calendar end known before the run.
    schedule.append((len(frame)-1,0.))
    cash=1e6;btc=0.;turn=0.;fees=0.;slip=0.;waived=0.;partials=0;orders=0;children=0;entries=0;active=0
    start=0;eq=np.empty(len(frame));logs=[];inventory=np.zeros(len(frame))
    for i,target in schedule:
        if btc<1e-5 and target==0:continue
        eq[start:i]=cash+btc*close[start:i];inventory[start:i]=btc;start=i
        mark=close[i-1]
        before=cash+btc*mark
        desired=target*before/mark
        if target>0 and btc>0 and abs(target-btc*mark/before)<band:continue
        delta=desired-btc
        if abs(delta)*mark<10:continue
        side=1 if delta>0 else -1
        remaining=abs(delta);pre=btc;orders+=1
        # Fixed participation instruction. No price/future volume is used for sizing or timing a signal.
        for minute in range(lag,60):
            vol,quote=tape[i,minute]
            if not (vol>0 and quote>0): continue
            vwap=quote/vol
            px=vwap*(1+side*impact)
            ts=int(seconds[i]+60*minute)
            fee=fee_at(ts,scenario)
            max_trade=cash/(px*(1+fee)) if side>0 else btc
            qty=math.floor(min(remaining,cap/px,rate*vol,max_trade)*1e5)*1e-5
            if qty*px<10:
                if remaining*mark<11 or max_trade*px<10:break
                continue
            paid=qty*px*fee
            cash-=side*qty*px+paid;btc+=side*qty
            require(cash>=-1e-6 and btc>=-1e-9,'margin')
            children+=1;fees+=paid;slip+=qty*abs(px-vwap)
            if not fee:waived+=qty*px*.001
            turn+=qty*px/before
            if record: logs.append([frame.index[i-1].isoformat(),pd.Timestamp(ts,unit='s',tz='UTC').isoformat(),target,side,qty,px,vwap,vol,paid,cash,btc])
            remaining-=qty
            if remaining*mark<10:break
        if remaining*mark>10 and (side==-1 or cash>10):partials+=1
        if pre*mark<10 and btc*mark>=10:entries+=1
    eq[start:]=cash+btc*close[start:];inventory[start:]=btc
    r=eq/np.r_[1e6,eq[:-1]]-1
    result=metrics(r)
    result.update(fee_usdt=fees,impact_usdt=slip,waived_usdt=waived,entries=entries,orders=orders,children=children,
       partial=partials,turnover=turn,final_cash=cash,final_btc=btc,mean_weight=np.mean(inventory*close/eq),terminal_residual_usdt=btc*close[-1])
    require(abs((eq[-1]/1e6-1)*100-result['cum_return_pct'])<1e-7,'equity mismatch')
    return result,r,pd.DataFrame(logs,columns=['signal_hour_open','fill','target','direction','qty','price','vwap','market_btc','fee','cash','balance'])
def market():
    b,later,prices=get_data()
    paper=b.loc['2021-10-01':]
    follow=later.loc[:'2024-07']
    m=pd.read_parquet(ROOT/'data/cache/btcusdt_1m_20200801_20231231.parquet').loc['2021-10-01':]
    require(m.index.is_unique and m.index.is_monotonic_increasing,'minute series')
    a=m.reindex(pd.date_range(paper.index[0],periods=len(paper)*60,freq='min'))
    # Repair only the missing 59 minutes of the final hour, from verified local trades/1s klines.
    import zipfile,io
    p=ROOT/'data/raw/seconds/BTCUSDT-1s-2023-12.zip'
    require(sha(p)==Path(str(p)+'.CHECKSUM').read_text().split()[0],'seconds integrity')
    with zipfile.ZipFile(p) as z,z.open(p.stem+'.csv') as stream:
        stream.seek(-1200000,2)
        stream.readline()
        data=pd.read_csv(io.BytesIO(stream.read()),header=None,usecols=[0,4,5,7])
    data.index=pd.to_datetime(data[0],unit='ms',utc=True)
    data=data.loc['2023-12-31 23:00':]
    require(data.index.equals(pd.date_range('2023-12-31 23:00',periods=3600,freq='s',tz='UTC')),'bad final hour')
    tail=data.resample('min').agg({4:'last',5:'sum',7:'sum'})
    tail.columns=['close','volume','quote_volume']
    np.testing.assert_allclose(tail.iloc[0],a.loc[tail.index[0],tail.columns].astype(float),atol=1e-6)
    require(a.loc[tail.index[1:],'close'].isna().all(),'unexpected prior tail')
    a.loc[tail.index[1:],tail.columns]=tail.iloc[1:].to_numpy()
    tail.to_csv(OUT/'verified_tail.csv')
    np.testing.assert_allclose(tail.volume.sum(),paper.volume.iloc[-1],atol=1e-6)
    daily=a.close.ffill().to_numpy()[59::60]
    gap=np.abs(daily-paper.close.to_numpy())
    require(np.max(gap)<1e-5,'Candle disagreement '+str(np.max(gap)))
    tape=a[['volume','quote_volume']].fillna(0).to_numpy().reshape(-1,60,2)
    later_tape=np.concatenate([np.load(f)['minute'] for f in sorted((D/'market').glob('2024-0[1-7].npz'))])
    return prices,{'paper':(paper,tape),'extension':(follow,later_tape)}
