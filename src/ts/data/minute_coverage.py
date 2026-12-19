"""UTC, exact coverage for the minute proxy. Keep the vendor archive immutable."""
import numpy as np
import pandas as pd

from ts.config import PROJECT_ROOT


def with_tail(minutes):
    path=PROJECT_ROOT/"data/cache/supplement_20231231_23.parquet"
    start=pd.Timestamp("2023-12-31 23:00",tz="UTC")
    if not path.is_file() or minutes.empty or minutes.index[-1]!=start:
        return minutes
    extra=pd.read_parquet(path)
    if not extra.index.equals(pd.date_range(start,periods=60,freq="min").as_unit(extra.index.unit)):
        raise ValueError("Bad minute supplement grid")
    if extra.attrs.get("source_sha256")!="08a07c75cea00d6d4737f8ac9d082030291e306696753e1ed8ff6550c1d9293b":
        raise ValueError("Unknown minute supplement")
    np.testing.assert_allclose(extra.iloc[0],minutes.loc[start,extra.columns],rtol=1e-8,atol=1e-7)
    return pd.concat([minutes,extra.iloc[1:]],verify_integrity=True)


def complete_indices(hours,minutes,length=100):
    if not minutes.is_monotonic_increasing or not minutes.is_unique or minutes.hasnans:
        raise ValueError("Invalid minute clock")
    end=hours+pd.Timedelta(hours=1)-pd.Timedelta(minutes=1)
    positions=minutes.get_indexer(end)
    ns=minutes.as_unit("ns").asi8
    if not len(ns):
        return np.zeros(len(hours),dtype=bool)
    breaks=np.r_[0,np.cumsum(np.diff(ns)!=60_000_000_000)]
    return (positions>=length-1)&(breaks[positions]==breaks[np.maximum(0,positions-length+1)])
