"""One-way test launcher. No system trading access. A repeat reads only the sealed verdict."""
from pathlib import Path
from archives22 import H,sha,ASSETS,months,AUX
import json,sys,datetime as dt
def verify():
    if not __debug__:raise RuntimeError('assertions required')
    for name,value in json.loads((H/'seal.json').read_text()).items():
        if sha(H/name)!=value:raise ValueError('changed '+name)
def receipts(folder):
    return {p.relative_to(folder).as_posix():sha(p) for p in sorted(folder.rglob('*')) if p.is_file() and p!=folder/'receipts.json'}
def ready():
    from datetime import datetime,timezone
    return datetime.now(timezone.utc).date().isoformat()>='2028-01-01' and (H.parent/'rev21/forward_final/outputs.json').is_file()
def run_once(window):
    if window not in ['new','future']:raise ValueError('unknown window')
    verify()
    root=H/'results';out=root/window
    if out.exists():
        if json.loads((out/'receipts.json').read_text())!=receipts(out):raise ValueError('receipt mismatch')
        print('Finalized',window,(out/'verdict.json').read_text());return
    if window=='future' and not ready():print('WAITING FOR FULL YEAR AND REV21 RECEIPT');return
    import portfolio22 as pf
    from portfolio22 import np,pd
    pf.c.lock.verify()
    b=root/'btc_new'
    if window=='future':
        import forward20 as f,tempfile
        ref=H.parent/'rev21/forward_final'
        for key,h in json.loads((ref/'outputs.json').read_text()).items():
            if sha(ref/key)!=h:raise ValueError('Rev21 result changed')
        if pf.c.lock.ready(H.parent/'rev20',dt.datetime.now(dt.timezone.utc).date().isoformat()) is None:raise ValueError('No Rev20 data')
        for a in ASSETS:
            for mo in months('2026-10','2027-12'):
                file=H/'archives'/f'{a}USDT-1h-{mo}.zip'
                if sha(file)!=json.loads(file.with_suffix('.json').read_text())['sha256']:raise ValueError('future archive')
        f.data12.A12=f.fetch.PUB;f.seconds12.D=H.parent/'rev20'
        with tempfile.TemporaryDirectory(dir=H) as tmp:
            f.fw.R17=Path(tmp)
            raw=f.fw.package('future',*f.fw.build(f.cfg['start'],f.cfg['end_exclusive']))
            b=root/'btc_future';pf.prepare_btc('future',b,raw)
        z=pd.read_parquet(b/'net.parquet');y=pd.read_parquet(ref/'net.parquet')
        assert z.index.equals(y.index) and len(y)==8760
        for m in pf.MODES:np.testing.assert_allclose(z[m+'_ref'],y[m+'_kd'],rtol=0,atol=1e-10)
    stage=root/(window+'_opening')
    stage.mkdir(exist_ok=False)
    (stage/'opened.json').write_text(json.dumps(dict(seal=sha(H/'seal.json'),time=dt.datetime.now(dt.timezone.utc).isoformat())))
    pf.run(window,stage,ASSETS,pf.MIX)
    pf.stats(stage)
    pf.portfolio(stage,b)
    verdict=json.loads((stage/'verdict.json').read_text())
    verdict['independent_alpha']=bool((pd.read_csv(stage/'factor.csv').low>0).all())
    t=pd.read_csv(stage/'portfolio.csv')
    verdict['beats_both']=all((g.set_index('arm').loc['kd',['cum','cagr','sharpe','sortino','mdd']]>g.set_index('arm').loc['rev21',['cum','cagr','sharpe','sortino','mdd']]).all() for _,g in t.groupby('mode'))
    verdict.update(prospective=window=='future',all_goals=verdict['supported'] and verdict['independent_alpha'] and verdict['beats_both'])
    (stage/'verdict.json').write_text(json.dumps(verdict,indent=2))
    (stage/'receipts.json').write_text(json.dumps(receipts(stage),indent=2))
    stage.rename(out);print(verdict)
if __name__=='__main__':run_once(sys.argv[1])

