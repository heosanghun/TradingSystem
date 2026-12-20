"""Offline only. Read verified monthly archives collected by Rev20, never place an order."""
from pathlib import Path
import json,sys,hashlib,tempfile,datetime as dt
H=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify():
    if not __debug__:raise RuntimeError('Do not disable assertions')
    for name,val in json.loads((H/'seal.json').read_text()).items():
        if sha(H/name)!=val:raise ValueError('modified dependency '+name)
def ready(root,day):
    cfg=json.loads((root/'protocol.json').read_text(encoding='utf-8-sig'))
    end=cfg['end_exclusive'];base=root/'forward'/end
    if day<end or not (base/'outputs.json').exists():return None
    for file,h in json.loads((base/'outputs.json').read_text()).items():
        if sha(base/file)!=h:raise ValueError('Rev20 output modified')
    r=json.loads((base/'run.json').read_text())
    if (r['begin'],r['end_exclusive'],r['final'],r['utc_hours'],r['code'])!=(cfg['start'],end,True,8760,sha(root/'lock.json')):raise ValueError('unexpected source')
    for name,v in r['archives'].items():
        if sha(root/'public'/name)!=v:raise ValueError('archive changed '+name)
    return base
def main(dry=False):
    if not dry:verify()
    V=H.parent/'rev20'
    ref=ready(V,dt.datetime.now(dt.timezone.utc).date().isoformat()) if not dry else None
    dest=H/'forward_final'
    if not dry:
        if ref is None:
            print('WAITING_CLOSED_YEAR UTC 2026-12-20 / 2027-12-20. No interim test or live order.')
            return
        if dest.exists():
            for name,h in json.loads((dest/'outputs.json').read_text()).items():
                if sha(dest/name)!=h:raise ValueError('changed output')
            print('Already complete', (dest/'verdict.json').read_text());return
    import run21 as r,stats21,isolated21
    import forward20 as f
    r.old.check()
    with tempfile.TemporaryDirectory(dir=H) as tmp:
        f.fw.R17=Path(tmp)
        stage=Path(tmp)/'output'
        if dry:
            ix,u=f.fw.package('nov',*f.fw.build('2026-11-01','2026-12-01'))
            orig,raw=r.e.load_data('nov')
            assert orig.equals(ix)
            for k in raw:r.np.testing.assert_allclose(raw[k],u[k],atol=1e-9,rtol=0)
            r.run(ix,u,'nov',stage)
            r.np.testing.assert_allclose(r.pd.read_parquet(stage/'net.parquet'),r.pd.read_parquet(H/'results/nov/net.parquet'),atol=1e-12,rtol=0)
            print('DRY PASS: archived November only, 720 hours, 14 arms');return
        f.data12.A12=f.fetch.PUB;f.seconds12.D=V
        ix,u=f.fw.package('future',*f.fw.build(f.cfg['start'],f.cfg['end_exclusive']))
        r.run(ix,u,'future',stage)
        net=r.pd.read_parquet(stage/'net.parquet');old=r.pd.read_parquet(ref/'net.parquet')
        assert net.index.equals(old.index) and len(net)==8760
        for m in r.MODES:
            r.np.testing.assert_allclose(net[m+'_rev20'],old[m+'_kd'],rtol=0,atol=1e-10)
            r.np.testing.assert_allclose(net[m+'_parent'],old[m+'_parent'],rtol=0,atol=1e-10)
        verdict=stats21.save(stage,prospective=True)
        try:isolated21.evaluate(ix,u,stage)
        except ValueError as exc:(stage/'secondary_invalid.txt').write_text(str(exc))
        (stage/'receipts.json').write_text(json.dumps(dict(seal=sha(H/'seal.json'),source=sha(ref/'outputs.json'))))
        (stage/'outputs.json').write_text(json.dumps({p.name:sha(p) for p in stage.iterdir()},indent=2))
        stage.rename(dest);print(verdict)
if __name__=='__main__':
    if sys.argv[1:] not in ([],['dry']):raise ValueError('invalid arguments')
    main(len(sys.argv)==2)

