from pathlib import Path
import http.client,ssl,re,threading,sys
HOST="data.binance.vision"
from urllib.parse import urlsplit
import os
proxy=urlsplit(os.environ.get("HTTPS_PROXY",""))
assert proxy.scheme=="http" and proxy.hostname in ("localhost","127.0.0.1","::1") and proxy.port
local=threading.local()
def restrict(event,args):
    if event=="socket.getaddrinfo" and args[0]!=proxy.hostname:raise PermissionError("unexpected host")
    if event=="http.client.connect" and (args[1]!=proxy.hostname or args[2]!=proxy.port or args[0]._tunnel_host!=HOST or args[0]._tunnel_port!=443):raise PermissionError("unexpected endpoint")
    if event=="subprocess.Popen":raise PermissionError("no subprocess")
sys.addaudithook(restrict)
def read_public(url):
    if not url.startswith(base) or not re.fullmatch(r'[A-Za-z0-9./_-]+',url[len(base):]):raise ValueError(url)
    if not hasattr(local,'conn'):
        local.conn=http.client.HTTPSConnection(proxy.hostname,proxy.port,timeout=45,context=ssl.create_default_context())
        local.conn.set_tunnel(HOST,443)
    c=local.conn
    try:
        c.request('GET',url[len('https://'+HOST):])
        response=c.getresponse()
        if response.status!=200:raise ValueError(response.status)
        return response.read()
    except Exception:
        c.close();raise
import hashlib,io,zipfile,json,time
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
R=D/'results';R.mkdir(exist_ok=True)
A=D/'public';A.mkdir(exist_ok=True)
base='https://data.binance.vision/data/'
def fetch(job):
    kind,month=job
    typ=kind
    if typ=='spotmin':kind='spot'
    if typ=='minute':kind='um'
    if typ in ('markmin','markday'):kind='mark'
    if typ=='second':kind='spot'
    folder={'spot':'spot/monthly/klines','um':'futures/um/monthly/klines','mark':'futures/um/monthly/markPriceKlines','rate':'futures/um/monthly/fundingRate'}[kind]
    url=base+folder+'/BTCUSDT/'+('BTCUSDT-fundingRate-' if kind=='rate' else '1h/BTCUSDT-1h-')+month+'.zip'
    if typ in ('minute','markmin','spotmin'):url=url.replace('1h','1m')
    if typ=='markday':url=url.replace('monthly','daily')
    if typ=='second':url=url.replace('1h','1s')
    dest=A/f'{typ}-{month}.zip'
    check=dest.with_suffix('.sha256')
    for i in range(3):
        try:
            digest=(check.read_text() if check.exists() else read_public(url+'.CHECKSUM').decode().split()[0])
            data=dest.read_bytes() if dest.exists() else read_public(url)
            assert hashlib.sha256(data).hexdigest()==digest and zipfile.ZipFile(io.BytesIO(data)).testzip() is None
            if not dest.exists():dest.write_bytes(data)
            check.write_text(digest)
            return (dest.name,digest,url)
        except Exception as e:
            if isinstance(e,PermissionError):raise
            if i==2 or str(e)=="404":print('error',dest,repr(e),flush=True);return (dest.name,None,url)
            time.sleep(1+i)
if __name__=='__main__':
    months=[f'{y}-{m:02}' for y in range(2021,2027) for m in range(1,13) if '2021-07'<=f'{y}-{m:02}'<='2026-11']
    jobs=[(k,m) for m in months for k in ['um','mark','rate','spot']]
    jobs=[j for j in jobs if j[1]<='2023-12' or j[1]=='2026-11' or (j[0]=='spot' and j[1]>='2025-10')]
    jobs.extend(('minute',m) for m in months if '2021-10'<=m<='2023-12' or m=='2026-11')
    jobs.append(('second','2026-11'))
    jobs.extend(('markmin',m) for m in ['2022-07','2022-10','2023-02'])
    jobs.extend(('markday',m) for m in ['2022-07-31','2022-10-02','2023-02-24'])
    original=len(jobs)
    jobs += [(k,m) for m in months if '2024-01'<=m<='2026-10' for k in ('minute','spotmin','rate','mark')]
    jobs.append(('markday','2026-06-29'))
    with ThreadPoolExecutor(4) as pool:
        out=list(pool.map(fetch,jobs))
    if not (R/'verified_sources.json').exists() and all(x[1] for x in out[:original]):
        (R/'verified_sources.json').write_text(json.dumps(out[:original],indent=1))
    (R/'all_sources.json').write_text(json.dumps(out,indent=1))
    print('verified',sum(bool(x[1]) for x in out),len(out))
