"""Stream and audit independent monthly archives, up to four workers."""
from concurrent.futures import ProcessPoolExecutor
from free_market import MONTHS,month_path,check_trade,RAW,OUT,trades
def worker(m):
    p=month_path(m)
    if p.is_file():
        try:
            result=check_trade(m,p)
            if result: print(m,len(result['days']),flush=True)
        except Exception as exc:print(m,exc,flush=True)
if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    (RAW/'binance').mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(worker,MONTHS))
    trades()
