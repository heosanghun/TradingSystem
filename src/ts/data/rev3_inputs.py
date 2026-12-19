"""Read-only inventory, explicit opt-in for verified second archive ingestion."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from ts.data.macro_fetcher import align_rev3
from ts.data.seconds_fetcher import download_month,prepare_month


def clock(cfg):
    return pd.date_range(cfg["period"]["warmup_start"],cfg["period"]["end_exclusive"],
                         freq="h",tz="UTC",inclusive="left")


def hourly(data,cfg,evidence=None):
    index=clock(cfg)
    frames={}
    stats=[]
    for name in cfg["assets"]:
        suffix="_20200801_20231231" if name=="BTCUSDT" else ("_20200725_20231231" if name.endswith("USDT") else "")
        path=data/"cache"/f"{name.lower()}_1h{suffix}.parquet"
        if not path.is_file():
            raise FileNotFoundError(path)
        raw=pd.read_parquet(path).sort_index()
        raw=raw.loc[(raw.index>=index[0])&(raw.index<=index[-1])]
        if not raw.index.is_unique or len(raw.index.difference(index)):
            raise ValueError(f"duplicate or off-grid {name}")
        frames[name]=raw
        present=raw.close.notna() & (raw.close>0)
        stats.append(dict(asset=name,rows=len(raw),start=str(raw.index.min()),end=str(raw.index.max()),
                          missing=int(len(index)-present.sum()),open=float(present.sum()/len(index)),duplicates=0))
    close,volume,opened=align_rev3(frames,index)
    btc=frames["BTCUSDT"].reindex(index)
    if evidence:
        from ts.data.rev3_reconcile import closed_marks
        from ts.data.seconds_fetcher import sha
        if sha(data/"cache/btcusdt_1h_20200801_20231231.parquet")!=evidence["hourly_sha256"]:
            raise ValueError("BTC source changed")
        btc=closed_marks(btc,evidence)
        opened["BTCUSDT"]=btc.tradable
        close["BTCUSDT"]=btc.close
    return btc,close,volume,opened,stats


def months(cfg):
    return pd.date_range(cfg["period"]["first_train_start"],cfg["period"]["end_exclusive"],
                         freq="MS",inclusive="left").strftime("%Y-%m").tolist()


def news_rows(data):
    news=pd.read_parquet(data/"news_headlines.parquet",columns=["published_at","headline"])
    news["published_at"]=pd.to_datetime(news.published_at,utc=True)
    return news.sort_values("published_at",kind="stable")


def inventory(data,cache,cfg,ingest=False,download=False,evidence=None):
    btc,_,_,op,stats=hourly(data,cfg)
    missing=btc.index[~op.BTCUSDT]
    unresolved=list(map(str,missing))
    if evidence:
        from ts.data.rev3_reconcile import closed_marks
        from ts.data.seconds_fetcher import sha
        if sha(data/"cache/btcusdt_1h_20200801_20231231.parquet")!=evidence["hourly_sha256"]:
            raise ValueError("BTC source changed")
        _=closed_marks(btc,evidence)
        unresolved=sorted(set(unresolved)-set(evidence["no_print_hours"]))
    news=news_rows(data)
    evaluation=(news.published_at>=pd.Timestamp(cfg["period"]["eval_start"],tz="UTC"))
    src=cfg["seconds"]["source"]
    seconds=[]
    previous=None
    for month in months(cfg):
        z=data/"LOB"/f"BTCUSDT-trades-{month}.zip"
        candle=data/"raw"/"seconds"/f"BTCUSDT-1s-{month}.zip"
        path=z if src=="spot_trades" else candle
        dest=cache/"seconds"/src/(month+".npz")
        if ingest and not dest.exists():
            if download and src=="binance_vision":
                path=download_month(candle.parent,month,cfg["seconds"]["url"])
            if path.exists():
                prepare_month(path,month,dest,cfg,previous)
        if dest.exists():
            with np.load(dest,allow_pickle=False) as pack:
                row=json.loads(str(pack["metadata"]))
                if row["source"]!=src or str(pack["config"])!=cfg["sha256"] or row["previous_close"]!=previous:
                    raise ValueError(f"stale seconds cache {month}")
            previous=row["last_close"]
        else:
            row=dict(month=month,source=src,missing_rate=None)
            previous=None
        row.update(trades_zip=z.exists(),candle_zip=candle.exists())
        seconds.append(row)
    if ingest and evidence:
        observed=sorted(t for row in seconds for t in row.get("no_print_hours",[]))
        if observed!=evidence["no_print_hours"]:
            raise ValueError("official seconds and verified trades disagree on no-print hours: "+str(set(observed)^set(evidence["no_print_hours"])))
    return dict(hourly=stats,unresolved_btc=unresolved,no_print_hours=evidence["no_print_hours"] if evidence else [],missing_btc=[str(t) for t in missing],seconds=seconds,
                news=dict(rows=len(news),eval_rows=int(evaluation.sum()),start=str(news.published_at.min()),
                          end=str(news.published_at.max()),duplicates=int(news.duplicated().sum()),
                          missing=int(news.isna().any(axis=1).sum())),
                passed=bool(not len(unresolved) and len(stats)==49 and len(news)==50008 and
                            not news.isna().any().any() and all(x["missing_rate"] is not None for x in seconds)))


def quality_md(report):
    text=["# 단계 1 자료 진단","", "정식 통과 여부는 실행 로그와 단계별 판정을 따른다. 미측정은 누락률 0을 의미하지 않는다.",
          "", "## 자산별 시간봉", "", "|자산|시작 UTC|끝 UTC|행|빈 시간|중복|개장 비율|","|---|---|---|---:|---:|---:|---:|"]
    for r in report["hourly"]:
        text.append("|{asset}|{start}|{end}|{rows}|{missing}|{duplicates}|{open:.2%}|".format(**r))
    text.extend(["","## BTC 누락 시각","",*report["missing_btc"],"","## 뉴스","",str(report["news"]),
                 "","## 1초 자료","","|월|현물 체결 ZIP|1초 봉 ZIP|미관측 비율|","|---|---|---|---|"])
    for r in report["seconds"]:
        rate="미측정" if r["missing_rate"] is None else f'{r["missing_rate"]:.6%}'
        text.append("|{month}|{trades_zip}|{candle_zip}|".format(**r)+rate+"|")
    text.extend(["","## R7 무체결 검증","",f"원본 미존재 {len(report['missing_btc'])}시간, 확인된 무체결 {len(report['no_print_hours'])}시간, 미해결 {len(report['unresolved_btc'])}시간."])
    return "\n".join(text)+"\n"
