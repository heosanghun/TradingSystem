from independent18 import *
s=pd.read_csv(R/'loaded.csv');b=pd.read_csv(H.parent/'rev18/results/loaded.csv')
assert s.module.str.replace('rev18_recheck','rev18',regex=False).equals(b.module) and s.sha256.equals(b.sha256)
pub=pd.concat([pd.read_csv(p,index_col='utc',parse_dates=True) for p in sorted((root/'review/hourly').glob('paper*.csv.gz'))])
ix=pd.date_range('2021-10-01',periods=19728,freq='h',tz='UTC')
print('hole',ix.difference(pub.index))
bars=pd.read_parquet(root/'data/cache/btcusdt_1h_20200801_20231231.parquet')
early=pd.read_csv(root/'data/cache/p05_sources/BTCUSDT_1h.csv',index_col='timestamp_utc',parse_dates=True).loc[:'2020-07']
close=pd.concat([early.close,bars.close]).asfreq('h').ffill()
px=close.loc[ix].to_numpy()
spot=pd.read_parquet(root/'data/cache/btcusdt_1m_20200801_20231231.parquet')
tail=pd.read_csv(H.parent/'rev7/results/verified_tail.csv',index_col=0,parse_dates=True)
tape=spot.loc['2021-10':].combine_first(tail).reindex(pd.date_range(ix[0],periods=len(ix)*60,freq='min'))[['volume','quote_volume']].fillna(0).to_numpy().reshape(-1,60,2)
one,two=target(close,ix)
q=pub.reindex(ix).ffill()
w=pd.DataFrame(dict(student=q.decision_student,rule=q.decision_rule,rounded=q.decision_rule.mul(2).round()/2,daily=one,rolling=two,blend=(one+two)/2),index=ix)
print('rounded vs daily different',sum(w.rounded!=w.daily),'2022 hours',w.loc['2022'].gt(0).sum().to_dict())
print('dates',w.loc['2022'].query('blend>0').index.normalize().unique())
w.to_parquet('bridge_weights.parquet')
def series(r):
    return dict(zip(fields,measure(r)),y2022=100*np.expm1(np.log1p(r.loc['2022']).sum()))
rows=[];paths=pd.DataFrame(index=ix)
for name in ['student','rule']:
    z=pub['net_'+name]
    rows.append(dict(engine='public',name=name,**series(z)))
    paths['public_'+name]=z
for name in w:
    v=w[name].to_numpy().copy();v[-25:]=0
    nav,n,end=execute(px,tape,v,'standard')
    assert end<10
    ret=pd.Series(np.diff(np.r_[1e6,nav])/np.r_[1e6,nav[:-1]],index=ix)
    rows.append(dict(engine='matched24',name=name,**series(ret)))
    paths['matched24_'+name]=ret
for tag in ['0000','1111']:
    ret=pd.read_parquet(R/'paper_standard_net.parquet')[tag]
    rows.append(dict(engine='native',name=tag,**series(ret)))
    paths['native_'+tag]=ret
paths.to_parquet('bridge_paths.parquet')
df=pd.DataFrame(rows);df.to_csv('bridge.csv',index=False);print(df.round(5).to_string(index=False))

