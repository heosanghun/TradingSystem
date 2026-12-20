"""BTC risk sizing. Select with development data only. No change to old ledgers."""
from pathlib import Path
import sys,json
P=Path(__file__).resolve().parent
U=P.parent/'rev22'
sys.path.insert(0,str(U))
import portfolio22 as b
from portfolio22 import pd,np,MODES
R=P/'results';R.mkdir(exist_ok=True)
def core(window,raw=None):
    b.c.lock.verify()
    ix,u=raw or b.btc_input(window)
    s=b.c.old.signals(ix,u);period='paper' if window=='dev' else 'future'
    out=R/('btc_'+window);out.mkdir(exist_ok=True)
    if window=='dev':
        if (P/'seal.json').exists():raise RuntimeError('locked')
        grid=[(beta,f) for beta in [.16,.18,.20,.22,.24] for f in [1.04,1.06,1.08,1.10,1.12]]
        grid=sorted(set(grid+[(beta,f) for beta in [.19,.20,.21,.22,.23] for f in [1.065,1.07,1.075,1.08,1.085,1.09]]))
        # Reproduce the selected satellite on development data before judging the combined portfolio.
        import policy23 as p
        ix2,u2,_=p.data()
        ids=np.arange(ix2.get_loc(pd.Timestamp('2021-10-01',tz='UTC'))-1,len(ix2)-72,72)
        assert ix2[ids[0]+1:].as_unit('ns').equals(ix.as_unit('ns'))
        obs=p.signals(ix2,u2,ids)
        alt={m:p.simulate(ix2,u2,ids,p.ASSETS,obs,'kd',json.loads((P/'policy.json').read_text()),m)[0] for m in MODES}
        rows=[]
        for beta,f in grid:
            for mode in MODES:
                z=b.c.get(ix,u,s,mode,[72,beta,.28,0.,336,-.12,f],period,budget=970000.)
                eq=970000*np.cumprod(1+z['net'])+alt[mode]
                rows.append([beta,f,mode,*b.c.old.metrics(eq/np.r_[1e6,eq[:-1]]-1)])
        t=pd.DataFrame(rows,columns='beta scale mode cum cagr sharpe sortino mdd ex5 ex90'.split())
        t.to_csv(out/'grid.csv',index=False)
        # Maximize worst relative safety margin across metrics, with no return threshold encoded.
        ref=pd.read_csv(U/'results/dev/portfolio.csv').query("arm=='kd'").set_index('mode')
        v=t.columns[3:]
        t['margin']=[min((w[v].astype(float)-ref.loc[w['mode'],v].astype(float))/ref.loc[w['mode'],v].astype(float).abs()) for _,w in t.iterrows()]
        beta,f=t.groupby(['beta','scale']).margin.min().idxmax()
        (P/'core.json').write_text(json.dumps([beta,f]))
        print(t[(t.beta==beta)&(t.scale==f)].round(4).to_string(index=False),flush=True)
    beta,f=json.loads((P/'core.json').read_text())
    paths={};rows=[]
    for mode in MODES:
        for arm in ['kd','direct']:
            sc=s.copy();sc['kd']=sc[arm]
            args=[72,beta,.28,0.,336,-.12,f]
            z=b.c.get(ix,u,sc,mode,args,period,budget=970000.)
            k=mode+'_'+arm
            paths[k]=z['net']
            o=z['orders'];assert (o.signal_cutoff<o.settled_at).all()
            np.testing.assert_allclose(o.fee,o.qty*(.001*o.price+.0005*o.future),rtol=0,atol=1e-7)
            o.to_csv(out/(k+'_fills.csv'),index=False)
            rows.append([mode,arm,len(o),o.fee.sum(),o.slippage.sum(),z['funding'].sum()])
            cut=len(ix)//2;v={a:d[:cut] for a,d in u.items()}
            s0=b.c.old.signals(ix[:cut],v);s0['kd']=s0[arm]
            short=b.c.get(ix[:cut],v,s0,mode,args,period,False,970000.)
            np.testing.assert_allclose(short['net'],z['net'][:cut],rtol=0,atol=1e-12)
    pd.DataFrame(paths,index=ix).to_parquet(out/'net.parquet')
    pd.DataFrame(rows,columns='mode arm count fee impact funding'.split()).to_csv(out/'cost.csv',index=False)
    print(window,beta,f)
if __name__=='__main__':
    if (P/'seal.json').exists():raise RuntimeError('locked')
    core('dev');core('new')

