"""List missing BTCUSDT pairs by default. Only retrieve the requested days with licensed access."""
import argparse, os, gzip, csv, hashlib, shutil, tempfile
from datetime import date,timedelta
from pathlib import Path
from urllib.request import Request,build_opener,HTTPRedirectHandler

class SafeRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        if not newurl.startswith('https://'):
            raise ValueError('HTTPS required')
        follow=super().redirect_request(req,fp,code,msg,headers,newurl)
        if follow: follow.remove_header('Authorization')
        return follow

def missing(left,right,root):
    if not date(2020,10,1)<=left<right<=date(2024,1,1):
        raise ValueError('development interval only; end is exclusive')
    day=left
    while day<right:
        for k in ('book_snapshot_25','trades'):
            path=root/f'{k}_{day}_BTCUSDT.csv.gz'
            if not path.exists():
                yield day,k,path
        day+=timedelta(days=1)

def validate(path,kind):
    with gzip.open(path,'rt',encoding='utf8') as stream:
        reader=csv.DictReader(stream)
        row=next(reader)
        required=['bids[24].price','asks[24].price'] if kind=='book_snapshot_25' else ['amount','side']
        if row['symbol']!='BTCUSDT' or row['exchange']!='binance' or not all(key in row for key in ['local_timestamp',*required]):
            raise ValueError('bad input columns or market')
        while stream.read(1<<20):pass

def fetch(day,kind,path,key):
    url=f'https://datasets.tardis.dev/v1/binance/{kind}/{day:%Y/%m/%d}/BTCUSDT.csv.gz'
    req=Request(url)
    req.add_unredirected_header('Authorization','Bearer '+key)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        temp=Path(tmp)/'stream.gz'
        with build_opener(SafeRedirect()).open(req,timeout=90) as stream,temp.open('xb') as out:
            shutil.copyfileobj(stream,out)
        validate(temp,kind)
        with temp.open('rb') as f:
            sha=hashlib.file_digest(f,'sha256').hexdigest()
        os.link(temp,path)
        print(path.name,sha,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--start',type=date.fromisoformat,default=date(2020,10,1))
    p.add_argument('--end',type=date.fromisoformat,default=date(2024,1,1))
    p.add_argument('--download',action='store_true')
    args=p.parse_args()
    needs=list(missing(args.start,args.end,Path('data/l2')))
    print(len(needs),'missing files')
    if args.download and needs:
        token=os.getenv('TARDIS_API_KEY')
        if not token:raise SystemExit('Licensed Tardis key unavailable. No download made.')
        for d,k,path in needs:fetch(d,k,path,token)
