"""Read-only forward simulator, deterministic prefix comparison and atomic releases."""
from run20 import *
import tempfile,shutil
import forward17 as fw
import stats20,collect20 as fetch
from data12 import A12
import data12,seconds12
def validation():
    # Compare raw November with its sealed tape package and historical Rev20 output.
    with tempfile.TemporaryDirectory(dir=H) as td:
        fw.R17=Path(td)
        ix,raw=fw.build('2026-11-01','2026-12-01')
        idx,u=fw.package('nov',ix,raw)
        old,v=e.load_data('nov');assert old.equals(idx)
        for key in v:np.testing.assert_allclose(v[key],u[key],atol=1e-9,rtol=0)
        test=Path(td)/'test';run('nov',ix,u,test)
        df=pd.read_parquet(test/'net.parquet')
        np.testing.assert_allclose(df,pd.read_parquet(R/'nov/net.parquet'),rtol=0,atol=1e-12)
        # Build a truncated input stream without the last 48 hours and compare.
        part=ix[:-48]
        for i in [len(part),len(ix)]:
            cut={k:a[:i] for k,a in raw.items()}
            _,w=fw.package('interim',ix[:i],cut)
            net=one(ix[:i],w,'future','standard','kd',False)[0]
            if i==len(part):ref=net
            else:np.testing.assert_allclose(net[:len(part)],ref,atol=1e-12,rtol=0)
        print('November raw replay 18 paths and 672h cutoff PASS')
def simulate(end):
    begin=cfg['start'];last=cfg['end_exclusive']
    if not begin<end<=last or end>fetch.utc().date().isoformat():raise ValueError('unclosed horizon')
    if end!=last and not end.endswith('-01'):raise ValueError('non-month boundary')
    root=H/'forward';root.mkdir(exist_ok=True)
    out=root/end
    if out.exists():raise FileExistsError(out)
    final=end==last
    data12.A12=fetch.PUB;seconds12.D=H
    with tempfile.TemporaryDirectory(dir=H) as td:
        fw.R17=Path(td)
        ix,raw=fw.build(begin,end)
        if not ix.equals(pd.date_range(begin,end,tz='UTC',freq='h',inclusive='left')):raise ValueError('UTC gap')
        ix,u=fw.package('future' if final else 'interim',ix,raw)
        stage=Path(td)/'provisional'
        run('future',ix,u,stage,terminal=final)
        t=pd.read_parquet(stage/'net.parquet')
        for prior in root.glob('20??-??-??'):
            if prior.name>=end:raise ValueError('invalid forward order')
            old=pd.read_parquet(prior/'net.parquet')
            if not old.index.equals(t.index[:len(old)]):raise ValueError('clock changed')
            np.testing.assert_allclose(old,t.iloc[:len(old)],rtol=0,atol=1e-10)
        if final:
            if len(t)!=8760:raise ValueError('expected one full year')
            stats20.save(stage,{'future':t})
        meta=dict(begin=begin,end_exclusive=end,utc_hours=len(t),final=final,code=fetch.sha(H/'lock.json'),
                  archives={p.name:fetch.sha(p) for p in fetch.PUB.glob('*.zip')})
        (stage/'run.json').write_text(json.dumps(meta,indent=2))
        (stage/'outputs.json').write_text(json.dumps({p.name:fetch.sha(p) for p in stage.iterdir()},indent=2))
        stage.rename(out)
if __name__=='__main__':
    check()
    if sys.argv[1:]==['dry']:validation()
    elif len(sys.argv)==2 and (H/'lock.json').exists():simulate(sys.argv[1])
    else:raise RuntimeError('lock and closed UTC date required')

