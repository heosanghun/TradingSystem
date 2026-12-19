"""Separate historical panel. 50k capital, 8 subaccounts. No intrahour forecasting."""
from study16 import *
from sklearn.ensemble import ExtraTreesRegressor
SYMS='eth bnb ada sol xrp ltc link doge'.split()
MINSTEP=[.0001,.001,.1,.01,.1,.001,.01,1.]
SAMPLES=['kd','hard','shifted','permuted','teacher','single','repeat','hold','market']
U=P/'alts';U.mkdir(exist_ok=True)
def data():
    ix=pd.date_range('2020-08-15','2023-12-31 23:00',freq='h',tz='UTC')
    maps={};meta=[]
    for s in SYMS:
        path=HERE.parents[1]/'data/cache'/f'{s}usdt_1h_20200725_20231231.parquet'
        raw=pd.read_parquet(path)
        assert raw.index.is_unique and raw.index.is_monotonic_increasing
        o=raw.reindex(ix)
        assert list(o.loc['2021-10':].index[o.close.loc['2021-10':].isna()])==[pd.Timestamp('2023-03-24 13:00',tz='UTC')]
        price=o.close.ffill();q=o.quote_volume.fillna(0);v=o.volume.fillna(0)
        assert price.min()>0 and price.notna().all()
        f=pd.DataFrame({str(n):np.log(price/price.shift(n)) for n in [6,24,48,72,168,720]})
        for n in [24,168,720]:
            f['vol'+str(n)]=f['6'].rolling(n).std()
            f['dd'+str(n)]=price/price.rolling(n).max()-1
        f['q']=np.log1p(q.rolling(24).sum())-np.log1p(q.rolling(168).sum()/7)
        f['buy']=(o.taker_buy_quote_vol.fillna(0).rolling(24).sum()/q.rolling(24).sum()).fillna(.5)
        maps[s]=(price.values,q.values,v.values,f)
        meta.append([s,sha(path),str(raw.index[0]),str(raw.index[-1])])
    pd.DataFrame(meta,columns=['symbol','sha256','begin','last']).to_csv(U/'sources.csv',index=False)
    for col in ['24','168']:
        mean=np.mean([maps[s][3][col].values for s in SYMS],axis=0)
        for s in SYMS:maps[s][3]['relative'+col]=maps[s][3][col]-mean
    return ix,maps
def sample(ix,maps):
    X=[];Y=[];loc=[];names=[]
    # For held inventory of 1,000 USDT. All candidates liquidate at the same horizon.
    for s,(price,q,v,f) in maps.items():
        feat=f.values
        for i in range(960,len(ix)-74,24):
            if not np.isfinite(feat[i]).all():continue
            e=np.array([i+2,i+26,i+50,i+73])
            if (q[e]<200000).any() or (v[e]<=0).any():continue
            sell=q[e]/v[e]/price[i]*(1-.0006)*(1-.001)
            # Proceeds from common inventory; single, repeated cuts versus holding.
            y=np.array([.2,0.,0.,.8])@sell-sell[-1]
            z=np.array([.2,.16,.128,.512])@sell-sell[-1]
            X.append(feat[i]);Y.append([1e4*y,1e4*z]);loc.append(i);names.append(s)
    return np.array(X),np.array(Y),np.array(loc),np.array(names)
def fit(ix,maps,first,downside):
    x,y,loc,names=sample(ix,maps)
    bank={};rows=[]
    for cut in pd.date_range(ix[first],ix[-1],freq='QS'):
        k=ix.get_loc(cut);tr=loc+73<k
        idx=np.flatnonzero(tr)
        assert (ix[loc[idx]+73]+pd.Timedelta(hours=1)<=cut).all()
        xx=x[idx];yy=y[idx]
        if downside:
            # Diagnostic after initial student abstained on all panel reviews.
            # Shrink tails, give greater weight to large losses avoided; temper labels by volatility.
            scale=np.maximum(xx[:,6:7]*1e4*np.sqrt(12),50.)
            yy=np.tanh(yy/scale)*np.where(yy>0,1.25,1.)
        def fitone(y,full=False):
            return ExtraTreesRegressor(n_estimators=72 if full else 18,max_depth=10 if full else 5,min_samples_leaf=32 if full else 16,
                max_features=.8,random_state=816 if full else 916,n_jobs=1).fit(xx,y)
        teacher=fitone(yy,True);p=teacher.predict(xx)
        roll=p.copy()
        for s in SYMS:
            take=names[idx]==s; roll[take]=np.roll(p[take],int(take.sum())//2,axis=0)
        bank[k]={s:trees(m) for s,m in dict(teacher=teacher,kd=fitone(p),hard=fitone(yy),shifted=fitone(roll),
                       permuted=fitone(np.random.default_rng(49).permutation(p))).items()}
        rows.append([cut,len(idx),ix[(loc[idx]+73).max()]+pd.Timedelta(hours=1)])
    pd.DataFrame(rows,columns=['cut','n','last_settlement']).to_csv(U/'folds.csv',index=False)
    return bank
def run(downside=False):
    global U
    U=P/("alts_risk" if downside else "alts");U.mkdir(exist_ok=True)
    verify16()
    ix,maps=data();start=ix.get_loc('2021-10-01 00:00');test=ix[start:]
    bank=fit(ix,maps,start,downside)
    schedules=np.array(list(bank));log=[];summary=[];wins=[];trades=[];tests=[];fold=[];dust=[]
    for mode in ['standard','stress']:
        impact,rate=(.0003,.01) if mode=='standard' else (.0006,.005)
        def trade(s,j,arm):
            price,q,v,feat=maps[s];step=MINSTEP[j]
            cash=6250.;units=0.;eq=np.zeros(len(test));held=np.zeros(len(test),bool)
            for i in range(start,len(ix),384):
                stop=min(i+384,len(ix));before=cash
                eq[i-start:stop-start]=cash
                if i+177>=len(ix) or (not downside and arm!='market' and price[i]<=price[i-720]):continue
                a=0;active=False;identifier=None
                def fill(h,want,side):
                    nonlocal cash,units
                    if min(q[h],q[h-2],v[h],v[h-2])<=0:return
                    req=min(want,rate*v[h-2],9900/price[h-2])
                    vol=math.floor(min(req,rate*v[h])/step+1e-8)*step
                    mid=q[h]/v[h];px=mid*(1+side*impact)
                    if abs(px/price[h-2]-1)>.08 or vol*px<10:return
                    fee=vol*px*.001
                    cash-=side*vol*px+fee;units+=side*vol
                    assert cash>=-1e-6 and units>=-1e-7 and vol*px<11000
                    trades.append([mode,arm,s,ix[h-2]+pd.Timedelta(hours=1),ix[h]+pd.Timedelta(hours=1),side,vol,px,fee,vol*mid*impact,cash])
                for h in range(i,i+178):
                    if h==i+2:fill(h,min(cash/1.09,9000)/price[i],1)
                    if h==i+24 and units*price[h]>=10:
                        k=schedules[schedules.searchsorted(h,side='right')-1]
                        if arm in bank[k]:
                            y=infer(bank[k][arm],feat.iloc[h].values)
                            a=int(y.argmax()+1) if y.max()>0 else 0
                        else:a={'single':1,'repeat':2,'hold':0,'market':0}[arm]
                        identifier=ix[h]
                    if (h==i+26 and a) or (h in (i+50,i+74) and a==2):fill(h,units*.2,-1)
                    if h>=i+169 and units>0:fill(h,units,-1)
                    eq[h-start]=cash+units*price[h];held[h-start]=units*price[h]>=10
                    active=active or held[h-start]
                if abs(units)>1e-7:
                    assert 0 < units*price[h] < 10
                    dust.append([mode,arm,s,ix[h],units,units*price[h]])
                    eq[h-start]=cash # Untradeable residual segregated and valued at zero.
                units=0.
                eq[i+178-start:stop-start]=cash
                if active:log.append([mode,arm,s,ix[i],identifier,a,cash-before])
            assert (eq>0).all()
            return eq,held
        ret={};masks={}
        for arm in SAMPLES:
            paths,flags=zip(*(trade(s,j,arm) for j,s in enumerate(SYMS)))
            eq=np.sum(paths,axis=0)
            ret[arm]=eq/np.r_[50000.,eq[:-1]]-1
            masks[arm]=np.any(flags,axis=0)
        btc=pd.read_parquet(P/'paper'/(mode+'_kd_ledger.parquet'))
        assert btc.index.as_unit('ns').equals(test.as_unit('ns'))
        eq=.95*btc.nav.values/1e6+.05*np.cumprod(1+ret['kd'])
        ret['blend']=eq/np.r_[1.,eq[:-1]]-1;masks['blend']=masks['kd']|btc.held.values
        frame=pd.DataFrame(ret,index=test);frame['cash']=0.
        frame.to_parquet(U/(mode+'_net.parquet'))
        for arm,x in ret.items():
            summary.append(dict(cost=mode,arm=arm,**metric(x)))
            for w in windows(test,x,masks[arm]):wins.append(dict(cost=mode,arm=arm,**w))
        tab=statistics(frame,[('kd',['hard','shifted','permuted']),('kd',['hold','market','repeat','single'])])
        tab['cost']=mode;tests.append(tab)
        for i in range(0,len(test),384):
            fold.append(dict(cost=mode,start=test[i],**(100*np.log1p(frame.iloc[i:i+384]).sum()).to_dict()))
    for name,t in [('summary',summary),('windows',wins),('periods',fold)]:pd.DataFrame(t).to_csv(U/(name+'.csv'),index=False)
    pd.DataFrame(dust,columns='cost arm symbol date units writeoff'.split()).to_csv(U/'dust.csv',index=False)
    pd.DataFrame(trades,columns='cost arm symbol decision settled side qty price fee slippage cash'.split()).to_csv(U/'orders.csv',index=False)
    pd.DataFrame(log,columns='cost arm symbol start review action pnl'.split()).to_csv(U/'episodes.csv',index=False)
    pd.concat(tests).to_csv(U/'tests.csv',index=False)
    print(pd.DataFrame(summary).round(3).to_string(index=False))
if __name__=='__main__':run('--downside' in sys.argv)
