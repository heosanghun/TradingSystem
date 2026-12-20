"""Fail-closed validation. New symbol results cannot be regenerated after opening."""
from evaluate23 import *
import evaluate22,core23
SEAL=P/'seal.json'
def receipts(root):return {f.relative_to(root).as_posix():sha(f) for f in sorted(root.rglob('*')) if f.is_file() and f!=root/'receipts.json'}
def previous():
    assert sha(U/'seal.json')=='8f004560cc721c3dcaebc39bd35217ce230d3a9a07d9576e6e5084376729a70d'
    evaluate22.verify();b.c.lock.verify()
    src=U/'results/new'
    assert receipts(src)==json.loads((src/'receipts.json').read_text())
def freeze():
    previous()
    assert not SEAL.exists() and not (R/'blind').exists() and not (R/'blind_opening').exists()
    files=[*P.glob('*.py'),*P.glob('*.ps1'),*P.glob('*.json'),P/'students.npz',U/'seal.json',U/'results/new/receipts.json']
    files.extend(p for p in R.rglob('*') if p.is_file())
    for a in NEW:
        for m in pd.date_range('2023-11-01','2026-11-01',freq='MS').strftime('%Y-%m'):
            f=P/'archives'/f'{a}USDT-1h-{m}.zip';meta=f.with_suffix('.json')
            assert sha(f)==json.loads(meta.read_text())['sha256']
            files.extend([f,meta])
    d={os.path.relpath(f,P).replace('\\','/'):sha(f) for f in sorted(set(files))}
    with SEAL.open('x') as fp:json.dump(d,fp,indent=2)
    print('seal',len(d),sha(SEAL),flush=True)
def verify():
    if not __debug__:raise ValueError('assertions required')
    for key,h in json.loads(SEAL.read_text()).items():
        if sha(P/key)!=h:raise ValueError(key)
    previous()
def once(name):
    assert name in ('blind','future')
    verify()
    target=R/name
    if target.exists():
        assert receipts(target)==json.loads((target/'receipts.json').read_text())
        print('verified',name);return
    if name=='future':
        prev=U/'results/future'
        if dt.datetime.now(dt.timezone.utc).year<2028 or not (prev/'receipts.json').is_file():
            print('WAITING for final Rev22 and closed year');return
        assert receipts(prev)==json.loads((prev/'receipts.json').read_text())
        for a in NEW:
            for m in pd.date_range('2026-10-01','2027-12-01',freq='MS').strftime('%Y-%m'):
                f=P/'archives'/f'{a}USDT-1h-{m}.zip'
                assert sha(f)==json.loads(f.with_suffix('.json').read_text())['sha256']
        import forward20 as fw,tempfile
        fw.data12.A12=fw.fetch.PUB;fw.seconds12.D=U.parent/'rev20'
        with tempfile.TemporaryDirectory(dir=P) as tmp:
            fw.fw.R17=Path(tmp)
            raw=fw.fw.package('future',*fw.fw.build(fw.cfg['start'],fw.cfg['end_exclusive']))
            assert len(raw[0])==8760
            core23.core('future',raw)
            ix,u=raw;s=b.c.old.signals(ix,u)
            for m in MODES:
                ref=b.c.get(ix,u,s,m,b.PARAM,'future',budget=970000.)
                np.testing.assert_allclose(ref['net'],pd.read_parquet(U/'results/btc_future/net.parquet')[m+'_kd'],atol=1e-10,rtol=0)
    temp=R/(name+'_opening');temp.mkdir(exist_ok=False)
    (temp/'opened.json').write_text(json.dumps(dict(seal=sha(SEAL),time=dt.datetime.now(dt.timezone.utc).isoformat())))
    evaluate(name,temp)
    (temp/'receipts.json').write_text(json.dumps(receipts(temp),indent=2))
    temp.rename(target)
if __name__=='__main__':
    import sys
    if not __debug__:raise ValueError('assertions required')
    if sys.argv[1]=='seal':freeze()
    elif sys.argv[1]=='verify':verify()
    else:once(sys.argv[1])

