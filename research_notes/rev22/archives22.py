"""Anonymous public market archives only. No account authentication. No signals in this module."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,zipfile,urllib.request,re,sys,time,concurrent.futures,os,tempfile
def restrict():
    import urllib.parse
    proxy=urllib.parse.urlsplit(urllib.request.getproxies().get('https',''))
    relay=(proxy.hostname,proxy.port) if proxy.hostname=='127.0.0.1' else None
    def audit(event,args):
        if event=='socket.getaddrinfo' and args[0]!='data.binance.vision' and args[:2]!=relay:raise PermissionError('non-archive DNS')
        if event=='socket.connect' and args[1][1]!=443 and args[1]!=relay:raise PermissionError('HTTPS only')
        if event=='urllib.Request':
            if args[1] is not None or args[3]!='GET' or not re.fullmatch(r'https://data\.binance\.vision/data/spot/monthly/klines/[A-Z]+USDT/1h/[A-Z]+USDT-1h-20[0-9]{2}-[0-9]{2}\.zip(?:\.CHECKSUM)?',args[0]):raise PermissionError('public archives only')
    sys.addaudithook(audit)
H=Path(__file__).resolve().parent
ASSETS='SOL DOGE DOT LTC LINK BCH TRX AVAX'.split()
AUX='ETH BNB ADA XRP'.split()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def months(start='2024-01',end='2026-11'):
    for n in range(2024*12,2028*12):
        m=f'{n//12:04d}-{n%12+1:02d}'
        if start<=m<=end:yield m
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):raise ValueError('no redirect')
def fetch(item):
    a,m=item
    assert a in ASSETS and m in list(months('2024-01','2027-12'))
    assert m<datetime.now(timezone.utc).strftime('%Y-%m')
    d=H/'archives';d.mkdir(exist_ok=True)
    file=f'{a}USDT-1h-{m}.zip'
    dest=d/file;receipt=dest.with_suffix('.json')
    url=f'https://data.binance.vision/data/spot/monthly/klines/{a}USDT/1h/'+file
    if receipt.exists():
        rec=json.loads(receipt.read_text())
        if rec['url']!=url or sha(dest)!=rec['sha256']:raise ValueError('cached hash '+file)
        return
    op=urllib.request.build_opener(NoRedirect)
    with op.open(url+'.CHECKSUM',timeout=18) as response:
        h,name=response.read(512).decode('ascii').split()
        if not re.fullmatch('[0-9a-f]{64}',h) or name.lstrip('*')!=file:raise ValueError('checksum')
    with tempfile.TemporaryDirectory(dir=d) as temp:
        p=Path(temp)/file
        with op.open(url,timeout=22) as resp:p.write_bytes(resp.read(3000000))
        if sha(p)!=h:raise ValueError('download hash')
        with zipfile.ZipFile(p) as z:
            assert z.namelist()==[file[:-4]+'.csv'] and z.infolist()[0].file_size<4000000 and not z.testzip()
        if not dest.exists():p.rename(dest)
        if sha(dest)!=h:raise ValueError('file changed')
        with receipt.open('x') as f:json.dump(dict(url=url,sha256=h,collected=datetime.now(timezone.utc).isoformat()),f)
def collect(start='2024-01',end='2026-11'):
    if not __debug__:raise RuntimeError('assertions required')
    work=[(a,m) for m in months(start,end) for a in ASSETS];n=len(work)
    for k in range(3):
        errors={}
        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            futures={pool.submit(fetch,v):v for v in work}
            for i,f in enumerate(concurrent.futures.as_completed(futures),1):
                if f.exception():errors[futures[f]]=str(f.exception())[:90]
                if i%40==0:print('archive integrity',i,len(work),'errors',len(errors),flush=True)
        if not errors:break
        print(len(errors),list(errors.items())[:4]);work=list(errors);time.sleep(2+k*2)
    if errors:raise RuntimeError('incomplete '+str(list(errors.items())[:3]))
    print('Verified ZIPs without market inspection',n)
if __name__=='__main__':restrict();collect()

