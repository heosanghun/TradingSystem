"""Benchmark BTC on the same time axis. 970k BTC, 30k alt, no double counting of capital."""
from test22 import *
import core22 as c
PARAM=[72,.24,.28,0.,336,-.12,1.04]
MIX=(336,.25)
def btc_input(window):
    if window=='dev':return c.old.e.load_data('paper')
    assert window=='new'
    seq=[c.old.e.load_data(n)for n in ['check','extra','proxy','nov']]
    ix=seq[0][0].append([p[0]for p in seq[1:]])
    assert ix.equals(pd.date_range('2024-01-01','2026-12-01',freq='h',inclusive='left',tz='UTC'))
    return ix,{k:np.concatenate([p[1][k] for p in seq])for k in seq[0][1]}
def prepare_btc(window,out,raw=None):
    c.lock.verify()
    ix,u=raw or btc_input(window);s=c.old.signals(ix,u)
    period='paper' if window=='dev' else 'future'
    out.mkdir(exist_ok=True,parents=True)
    series={};cost=[]
    for m in MODES:
        ref=c.old.one(ix,u,period,m,s,'kd')
        if window=='dev':
            archived=pd.read_parquet(c.old.R/'paper/net.parquet')
            np.testing.assert_allclose(ref['net'],archived[m+'_kd'],atol=1e-12,rtol=0)
        series[m+'_ref']=ref['net']
        for arm in ['kd','direct']:
            sc=s.copy();sc['kd']=s[arm]
            z=c.get(ix,u,sc,m,PARAM,period,budget=970000.)
            k=m+'_'+arm
            series[k]=z['net'];o=z['orders']
            np.testing.assert_allclose(o.fee,o.qty*(.001*o.price+.0005*o.future),atol=1e-7,rtol=0)
            assert (o.signal_cutoff<o.settled_at).all()
            o.to_csv(out/(k+'_fills.csv'),index=False)
            pd.DataFrame(z['balances'],index=ix,columns='cash btc pair equity'.split()).assign(funding=z['funding'],target=z['target']).to_parquet(out/(k+'_balances.parquet'))
            cost.append([m,arm,len(o),o.fee.sum(),o.slippage.sum(),z['funding'].sum()])
            cut=len(ix)//2;v={a:b[:cut] for a,b in u.items()}
            cut_s=c.old.signals(ix[:cut],v);cut_s['kd']=cut_s[arm]
            short=c.get(ix[:cut],v,cut_s,m,PARAM,period,False,970000.)
            np.testing.assert_allclose(short['net'],z['net'][:cut],rtol=0,atol=1e-12)
    pd.DataFrame(series,index=ix).to_parquet(out/'net.parquet')
    pd.DataFrame(cost,columns='mode arm fills fees impact funding'.split()).to_csv(out/'cost.csv',index=False)
def portfolio(out,btc):
    f=pd.read_parquet(btc/'net.parquet');alt=pd.read_parquet(out/'nav.parquet')
    assert alt.index.equals(f.index)
    results=[];net={};core={};uses=[]
    for m in MODES:
        core[m]=f[m+'_kd']
        versions={'rev21':1e6*(1+f[m+'_ref']).cumprod()}
        for a in ARMS+['all_direct']:
            btcarm='direct' if a=='all_direct' else 'kd'
            altarm='direct' if a=='all_direct' else a
            versions[a]=970000*(1+f[m+'_'+btcarm]).cumprod()+alt[m+'_'+altarm]
        for a,v in versions.items():
            r=v.values/np.r_[1e6,v.values[:-1]]-1
            results.append([m,a,*c.old.metrics(r)])
            net[m+'_'+a]=r
        # Income by non-overlapping 30-day groups. USD changes on original capital.
        for a in ['rev21','kd','all_direct']:
            flows=np.diff(np.r_[1e6,versions[a].values])
            blocks=np.add.reduceat(flows,np.arange(0,len(flows),720))
            uses.append([m,a,*spread(blocks)])
    residual(out,core)
    pd.DataFrame(uses,columns='mode arm top30 effective30 ex5blocks_usdt'.split()).to_csv(out/'fund_spread.csv',index=False)
    t=pd.DataFrame(results,columns='mode arm cum cagr sharpe sortino mdd ex5 ex90'.split())
    t.to_csv(out/'portfolio.csv',index=False)
    pd.DataFrame(net,index=f.index).to_parquet(out/'fund_returns.parquet')
    print(t[t.arm.isin(['rev21','kd','all_direct','cash'])].round(4).to_string(index=False))
if __name__=='__main__':
    if (H/'seal.json').exists():raise RuntimeError('sealed')
    for name in ['dev','new']:
        prepare_btc(name,R/('btc_'+name))
    for name,assets in [('dev',ASSETS),('auxiliary',AUX)]:
        run('dev',R/name,assets,MIX);stats(R/name);portfolio(R/name,R/'btc_dev')

