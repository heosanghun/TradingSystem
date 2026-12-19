"""Public archived BTCUSDT bars only. Never loads credentials. Restricts redirects and verifies archives."""
import datetime as dt,hashlib,json,os,re,shutil,sys,tempfile,urllib.request,zipfile
from pathlib import Path
H=Path(__file__).resolve().parent;PUB=H/'public';OLD=H.parent/'rev12/public'
cfg=json.loads((H/'protocol.json').read_text(encoding='utf-8-sig'))
kinds={'spot':'spot/monthly/klines/BTCUSDT/1h/BTCUSDT-1h','second':'spot/monthly/klines/BTCUSDT/1s/BTCUSDT-1s',
 'minute':'futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m','mark':'futures/um/monthly/markPriceKlines/BTCUSDT/1h/BTCUSDT-1h',
 'rate':'futures/um/monthly/fundingRate/BTCUSDT/BTCUSDT-fundingRate'}
def utc():return dt.datetime.now(dt.timezone.utc)
def month_add(m,n):
    v=int(m[:4])*12+int(m[5:])-1+n
    return f'{v//12:04d}-{v%12+1:02d}'
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):raise ValueError('No redirects')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def path(kind,m):
    if not re.fullmatch(r'20[0-9]{2}-(0[1-9]|1[0-2])',m):raise ValueError('month')
    return 'https://data.binance.vision/data/'+kinds[kind]+'-'+m+'.zip'
def public(kind,m,checksum):
    if m>=utc().strftime('%Y-%m'):raise ValueError('open month')
    uri=path(kind,m)+('.CHECKSUM' if checksum else '')
    return urllib.request.build_opener(NoRedirect).open(uri,timeout=45)
def checksum(k,m):
    with public(k,m,True) as response:line=response.read(1024).decode('ascii').split()
    if not line or not re.fullmatch('[0-9a-fA-F]{64}',line[0]):raise ValueError('checksum format')
    return line[0].lower()
def verify(p,k,m,expected):
    if not re.fullmatch('[0-9a-f]{64}',expected) or sha(p)!=expected:raise ValueError('archive digest '+p.name)
    with zipfile.ZipFile(p) as z:
        if z.namelist()!=[path(k,m).split('/')[-1][:-4]+'.csv'] or z.infolist()[0].file_size>1_500_000_000 or z.testzip():raise ValueError('archive content')
def fetch(k,m,local=False,root=PUB):
    root.mkdir(exist_ok=True,parents=True)
    dest=root/f'{k}-{m}.zip';sig=dest.with_suffix('.sha256')
    if dest.exists() and sig.exists():
        exp=sig.read_text().strip()
        if sha(dest)!=exp:raise ValueError('cached data changed '+dest.name)
        return exp
    old=OLD/dest.name
    exp=old.with_suffix('.sha256').read_text().strip() if local else checksum(k,m)
    if sig.exists() and sig.read_text().strip()!=exp:raise ValueError('checksum changed')
    if dest.exists():verify(dest,k,m,exp)
    else:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            p=Path(tmp)/dest.name
            with (old.open('rb') if local else public(k,m,False)) as r,p.open('xb') as f:
                while chunk:=r.read(1048576):
                    if f.tell()+len(chunk)>300000000:raise ValueError('size limit')
                    f.write(chunk)
            verify(p,k,m,exp)
            p.rename(dest)
    if not sig.exists():
        with sig.open('x') as f:f.write(exp)
    with (root/'receipts.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(dict(time=utc().isoformat(),name=dest.name,sha256=exp,source='local history' if local else path(k,m)))+'\n')
    return exp
def collect():
    start=cfg['start'][:7];end=cfg['end_exclusive'][:7];month=utc().strftime('%Y-%m')
    for i in range(-13,0):fetch('spot',month_add(start,i),True)
    m=start
    while m<month and m<=end:
        for kind in kinds:fetch(kind,m)
        m=month_add(m,1)
    return m
if __name__=='__main__':
    if sys.argv[1:]==['probe']:
        print('Published prior archive hash agrees:',checksum('spot','2026-11')==(OLD/'spot-2026-11.sha256').read_text().strip())
    elif not sys.argv[1:]:print('Next month:',collect())
    else:raise ValueError('unexpected arguments')

