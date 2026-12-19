"""Causal feature cache. Use only pinned local weights. Never loads sentiment logits."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from prior.chart_renderer import CandlestickChartRenderer,normalize_chart_batch_to_tensor
from prior.encoders import TechnicalIndicatorCalculator

DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
REV="0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"


def hourly_news(news,embeddings,index):
    # Index is the open time. Headlines published at the close wait for the next bar.
    hours=pd.date_range(index.min(),index.max(),freq="h")
    s=pd.DataFrame(embeddings,index=news.published_at.dt.floor("h"))
    s=s.groupby(level=0).mean().reindex(hours,fill_value=0.)
    return s.ewm(alpha=.08,adjust=False).mean().loc[index].to_numpy("float32")


@torch.inference_mode()
def text(index):
    from transformers import AutoTokenizer,AutoModel
    path=Path.home()/".cache/huggingface/hub/models--ProsusAI--finbert/snapshots"/REV
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModel.from_pretrained(path,local_files_only=True).eval().to(DEVICE)
    news=pd.read_parquet("data/news.parquet").sort_values("published_at",kind="stable")
    news["headline"]=news.headline.str.replace(r"\s+"," ",regex=True).str.strip()
    news=news.dropna(subset=["headline","published_at"]).drop_duplicates("headline")
    news=news[news.headline.ne("")]
    out=[]
    for i in range(0,len(news),128):
        batch=tokenizer(news.headline.iloc[i:i+128].tolist(),padding=True,truncation=True,
                        max_length=96,return_tensors="pt").to(DEVICE)
        out.append(model(**batch).last_hidden_state[:,0].cpu().numpy())
    f=hourly_news(news,np.vstack(out),index)
    np.save("artifacts/news.npy",f)
    stats=dict(revision=REV,n=len(news),evaluation=int((news.published_at>="2021-10-01").sum()),
               dims=f.shape,device=str(DEVICE),first=str(news.published_at.min()),last=str(news.published_at.max()))
    Path("results/news.json").write_text(json.dumps(stats,indent=2))
    print(stats,flush=True)


@torch.inference_mode()
def image(d):
    from torchvision.models import resnet18,ResNet18_Weights
    model=torch.nn.Sequential(*list(resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).children())[:-2]).to(DEVICE).eval()
    cache=np.lib.format.open_memmap("artifacts/chart.tmp",mode="w+",shape=(len(d),512,7,7),dtype="float16")
    renderer=CandlestickChartRenderer()
    for i in range(0,len(d),128):
        left=max(i-59,0)
        batch=renderer.render_series_uint8(d.iloc[left:i+128])[i-left:]
        cache[i:i+len(batch)]=model(normalize_chart_batch_to_tensor(batch,DEVICE)).half().cpu().numpy()
        if i%4096==0: print("charts",i,flush=True)
    del cache
    Path("artifacts/chart.tmp").replace("artifacts/chart.npy")


if __name__=="__main__":
    torch.set_num_threads(4)
    d=pd.read_parquet("data/btc.parquet")
    np.save("artifacts/tech.npy",TechnicalIndicatorCalculator().compute(d).to_numpy("float32"))
    if not Path("artifacts/news.npy").exists(): text(d.index)
    if not Path("artifacts/chart.npy").exists(): image(d)
