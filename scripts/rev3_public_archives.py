"""Acquire public Binance Spot klines without account credentials. Never overwrite a validated file."""
import hashlib, time, zipfile, argparse, os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests


def get(task):
    interval,month,folder=task
    folder.mkdir(exist_ok=True,parents=True)
    name=f"BTCUSDT-{interval}-{month}.zip"
    base=f"https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/{interval}/{name}"
    path=folder/name
    sidecar=folder/(name+".CHECKSUM")
    for retry in range(4):
        try:
            if not sidecar.exists():
                checksum=requests.get(base+".CHECKSUM",timeout=30)
                checksum.raise_for_status()
                row=checksum.text.strip()
            else:
                row=sidecar.read_text().strip()
            digest,identifier=row.split()
            if identifier.strip("*")!=name or len(digest)!=64 or not int(digest,16):
                raise ValueError("bad sidecar")
            tmp=folder/(name+".part")
            h=hashlib.sha256()
            if not path.exists():
                with requests.get(base,stream=True,timeout=(12,75)) as obj:
                    obj.raise_for_status()
                    with tmp.open("wb") as out:
                        for block in obj.iter_content(1<<20):
                            out.write(block)
                            h.update(block)
            else:
                with path.open("rb") as stream:
                    h=hashlib.file_digest(stream,"sha256")
            if h.hexdigest()!=digest.lower():
                raise ValueError("checksum mismatch")
            with zipfile.ZipFile(path if path.exists() else tmp) as z:
                member,=[v for v in z.namelist() if v.endswith(".csv")]
                with z.open(member) as f:
                    if len(f.readline().split(b","))!=12:
                        raise ValueError("invalid columns")
            if not sidecar.exists():
                sidecar.write_text(row+"\n")
            if not path.exists():
                tmp.rename(path)
            return (name,path.stat().st_size)
        except (requests.RequestException,ValueError,zipfile.BadZipFile) as error:
            if retry>=3:
                raise RuntimeError(name+" "+str(error)[:200]) from error
            time.sleep(2**retry)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--interval",choices=["1h","1s"],required=True)
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    months=[f"{y}-{m:02d}" for y in range(2020,2024) for m in range(1,13) if y>2020 or m>=(10 if args.interval=="1s" else 8)]
    folder=args.data/"raw"/("seconds" if args.interval=="1s" else "rev3_hours")
    failures=[]
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs=[pool.submit(get,(args.interval,m,folder)) for m in months]
        for job in as_completed(jobs):
            try:
                print(job.result(),flush=True)
            except Exception as e:
                print(str(e),flush=True)
                failures.append(str(e))
    if failures:
        raise SystemExit(len(failures))
