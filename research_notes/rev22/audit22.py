"""Independent read-only checks of frozen financial outputs; write diagnostics outside test folders."""
from evaluate22 import verify,receipts
from portfolio22 import *
def main():
    verify();c.lock.verify()
    assert receipts(R/'new')==json.loads((R/'new/receipts.json').read_text())
    assert json.loads((R/'new/opened.json').read_text())['seal']==sha(H/'seal.json')
    original=(H.parent/'rev17/engine17.py').read_text(encoding='utf-8-sig').split('def replay17(idx',1)[1]
    adapted=(H/'funded22.py').read_text(encoding='utf-8-sig').split('def replay22(capital,idx',1)[1]
    assert original.replace('cash=capital=1e6','cash=float(capital)')==adapted
    l=pd.read_csv(R/'training.csv');assert (pd.to_datetime(l.latest_settled,utc=True)<pd.to_datetime(l.cutoff,utc=True)).all()
    assert l.cutoff.max()=='2024-01-01 00:00:00+00:00'
    checkdir=H/'audit';checkdir.mkdir(exist_ok=True)
    info=[]
    for n in ['dev','new']:
        out=R/n;ix,u=btc_input(n);btc=R/('btc_'+n)
        f=pd.read_parquet(out/'fills.parquet');t=pd.read_csv(out/'trades.csv')
        data0=pd.read_parquet(out/'nav.parquet');net=pd.read_parquet(out/'fund_returns.parquet')
        assert net.index.as_unit('ns').equals(data0.index.as_unit('ns')) and data0.index.as_unit('ns').equals(ix.as_unit('ns'))
        np.testing.assert_allclose(f.fee,f.filled*f.price*.001,rtol=0,atol=1e-8)
        np.testing.assert_allclose(f.impact,f.filled*f.mid*np.where(f['mode']=='standard',.0003,.0006),rtol=0,atol=1e-8)
        assert (f.execution_index==f.order_index+2).all() and (f.observed<f.settled).all()
        start=pd.to_datetime(t.start,utc=True)
        assert ((start-ix[0]).dt.total_seconds()==t.cohort*PERIOD*3600).all()
        assert (t.last_offset<=PERIOD).all() and (t.groupby(['mode','arm','cohort']).size()<=3).all()
        with np.load(out/'paired.npz') as rows:
            assert np.all(np.diff(rows['clock'])==72*3600*10**9)
            why=[]
            for j,sym in enumerate(ASSETS):
                for h,stamp in enumerate(rows['clock']):
                    k=rows['score_kd'][h,j]
                    why.append([pd.to_datetime(stamp,unit='ns',utc=True),sym,k[0],k[1],abs(k[0]-k[1]),rows['actions_kd'][h,j],rows['actions_direct'][h,j],rows['standard_kd'][h,j],rows['standard_direct'][h,j]])
            pd.DataFrame(why,columns='utc symbol early delayed abs_margin kd_action direct_action kd_net direct_net'.split()).to_csv(checkdir/(n+'_decisions.csv'),index=False)
        for m in MODES:
            for a in ['kd','direct']:
                k=m+'_'+a;b=pd.read_parquet(btc/(k+'_balances.parquet'));o=pd.read_csv(btc/(k+'_fills.csv'))
                h=o.hour.to_numpy(int);signed=o.qty*o.side
                def agg(v):return np.bincount(h,weights=v,minlength=len(ix))
                long=agg(signed*(o.leg!='transfer')).cumsum();short=agg(signed*(o.leg!='btc')).cumsum()
                fund=np.r_[0,short[:-1]]*u['mark_open']*u['rates']
                cash=970000.+(agg(signed*(o.future-o.price)-o.fee)+fund).cumsum()-short*u['mark']
                np.testing.assert_allclose(cash+long*u['spot'],b.equity,rtol=0,atol=1e-4)
                np.testing.assert_allclose(fund,b.funding,rtol=0,atol=1e-5)
            for a in ARMS:
                k=m+'_'+a
                g=f[(f['mode']==m)&(f.arm==a)].copy()
                trades=t[(t['mode']==m)&(t.arm==a)]
                delta=-(g.side*g.price*g.filled+g.fee).sum()
                np.testing.assert_allclose(delta,trades.net_usdt.sum(),rtol=0,atol=1e-6)
                np.testing.assert_allclose(delta,data0[k].iloc[-1]-NAV,rtol=0,atol=1e-6)
                startnav=pd.read_parquet(btc/(m+'_kd_balances.parquet')).equity
                np.testing.assert_allclose(startnav+data0[k],1e6*np.cumprod(1+net[k]),rtol=0,atol=1e-5)
                gross=delta+g.fee.sum()+g.impact.sum()
                info.append([n,m,a,len(g),gross,g.fee.sum(),g.impact.sum(),delta,gross/max(1,(g.mid*g.filled).sum())*1e4])
        perf=pd.read_csv(out/'portfolio.csv')
        for record in perf.itertuples():
            k=record.mode+'_'+record.arm
            x=net[k];v=np.r_[1,(1+x).cumprod()]
            mu=x.mean()*np.sqrt(8760)
            m=[100*(v[-1]-1),100*(v[-1]**(8760/len(x))-1),mu/x.std(),mu/np.sqrt(np.mean(x.clip(upper=0)**2)),100*(v/np.maximum.accumulate(v)-1).min()]
            np.testing.assert_allclose(m,[record.cum,record.cagr,record.sharpe,record.sortino,record.mdd],atol=1e-7,rtol=0)
        print(n,len(f),len(perf),'fills and paths verified')
    q=pd.DataFrame(info,columns='sample mode arm fills before_fee_impact fees impact net breakeven_cost_bp'.split())
    q.to_csv(checkdir/'cost_bridge.csv',index=False)
    print(q.query("arm=='kd'").round(4).to_string(index=False))
    print('PASS')
if __name__=='__main__':main()

