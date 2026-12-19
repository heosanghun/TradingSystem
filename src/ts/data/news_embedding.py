"""FinBERT-only news; no legacy logits or generated vectors."""
import numpy as np
import pandas as pd


def aggregate(times, vectors, grid, span=24):
    times=pd.DatetimeIndex(pd.to_datetime(times,utc=True))
    if times.hasnans or not grid.is_unique or grid.tz is None:
        raise ValueError("timestamps")
    # The left-closed bucket excludes a headline exactly at decision time.
    bucket=times.floor("h")
    counts=pd.Series(1,index=bucket).groupby(level=0).sum().reindex(grid,fill_value=0)
    df=pd.DataFrame(vectors,index=bucket)
    hourly=df.groupby(level=0).mean().reindex(grid).ffill().fillna(0.)
    return hourly.ewm(span=span,adjust=False).mean().to_numpy("float32"),counts.to_numpy()


def encode_news(news,grid,folder,out,settings,device):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    net=AutoModelForSequenceClassification.from_pretrained(folder,local_files_only=True,
        use_safetensors=True).eval().requires_grad_(False).to(device)
    rows=[]
    with torch.inference_mode():
        for i in range(0,len(news),settings["batch"]):
            texts=news.headline.iloc[i:i+settings["batch"]].tolist()
            batch=tokenizer(texts,padding=True,truncation=True,max_length=512,return_tensors="pt").to(device)
            if settings["mode"]=="embedding":
                y=net.base_model(**batch).last_hidden_state[:,0,:]
            else:
                y=net(**batch).logits
            rows.append(y.cpu().float().numpy())
    vec=np.concatenate(rows)
    np.savez_compressed(out.with_suffix(".npz"),vectors=vec,time=pd.DatetimeIndex(news.published_at).as_unit("ns").asi8)
    x,n=aggregate(news.published_at,vec,grid,settings["ewma_span"])
    result=pd.DataFrame({"time":grid+pd.Timedelta(hours=1),"embedding":list(x),"count":n})
    result.to_parquet(out,index=False)
    return x,n
