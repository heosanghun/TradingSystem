"""Rebuild the truncated final BTC hour from authenticated monthly trades, offline."""
from pathlib import Path
import hashlib,zipfile,json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/"data/cache"
START=pd.Timestamp("2023-12-31 23:00",tz="UTC")


def main():
    source=ROOT/"data/LOB/BTCUSDT-trades-2023-12.zip"
    with source.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    if digest!=Path(str(source)+".CHECKSUM").read_text().split()[0]:
        raise ValueError("checksum mismatch")
    with zipfile.ZipFile(source) as z, z.open(source.stem+".csv") as f:
        # The authenticated rows at the end of the archive fit in a small buffer.
        f.seek(max(0,z.getinfo(source.stem+".csv").file_size-16*1024**2))
        f.readline()
        a=pd.read_csv(f,names="id price qty quote ms maker match".split())
    boundary=START.value//1000000
    if a.ms.min()>=boundary:
        raise ValueError("tail does not cover full hour")
    a=a.loc[a.ms>=boundary].copy()
    if not (a.id.diff().dropna().eq(1).all() and a.ms.is_monotonic_increasing and
            a.ms.max()<boundary+3600000 and a.maker.dtype==bool):
        raise ValueError("invalid trades")
    a["buy"]=a.qty.where(~a.maker,0)
    a["buy_quote"]=a.quote.where(~a.maker,0)
    m=a.groupby(pd.to_datetime(a.ms,unit="ms",utc=True).dt.floor("min")).agg(
        open=("price","first"),high=("price","max"),low=("price","min"),close=("price","last"),
        volume=("qty","sum"),quote_volume=("quote","sum"),num_trades=("id","size"),
        taker_buy_base_vol=("buy","sum"),taker_buy_quote_vol=("buy_quote","sum"))
    if not m.index.equals(pd.date_range(START,periods=60,freq="min").as_unit(m.index.unit)):
        raise ValueError("incomplete grid")
    hour=pd.read_parquet(CACHE/"btcusdt_1h_20200801_20231231.parquet").loc[START]
    original=pd.read_parquet(CACHE/"btcusdt_1m_20200801_20231231.parquet").loc[START]
    np.testing.assert_allclose(m.iloc[0],original[m.columns],rtol=1e-8,atol=1e-7)
    totals=m.sum()
    totals.update(pd.Series(dict(open=m.open.iloc[0],close=m.close.iloc[-1],high=m.high.max(),low=m.low.min())))
    np.testing.assert_allclose(totals,hour[m.columns],rtol=1e-8,atol=1e-7)
    m.index.name="timestamp"
    m.attrs.update(source_sha256=digest,raw_trades=len(a))
    dest=CACHE/"supplement_20231231_23.parquet"
    if dest.exists():
        pd.testing.assert_frame_equal(pd.read_parquet(dest),m)
    else:
        m.to_parquet(dest)
    print(dest,len(m),len(a),digest)


if __name__=="__main__":
    main()
