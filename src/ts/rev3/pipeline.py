"""Stages 0..10. No access to exchange accounts; only explicit public archive downloads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np
import pandas as pd
from ts.config import PROJECT_ROOT,load_rev3
from ts.data.rev3_inputs import clock,hourly,inventory,months,quality_md,news_rows
from ts.data.seconds_fetcher import sha
from ts.eval.execution import performance
from ts.eval.splits_rev3 import split_folds
from ts.ledger import read_git_state
from ts.rev3.reporting import render,record

NAMES=("baseline","data","common","news","study1","hypergraph","study2","teacher",
       "study3","evaluation","publication")
STAGES={2:"wp0",4:"study1",6:"study2",8:"study3",9:"baselines"}


def write_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,
                               default=lambda x:x.item()),encoding="utf8")


def read(path):
    return json.loads(path.read_text("utf8"))


def run_tests(paths,folder):
    env=dict(os.environ,HF_HUB_OFFLINE="1",PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",HF_HUB_DISABLE_TELEMETRY="1")
    env["PYTHONPATH"]=os.pathsep.join(str(PROJECT_ROOT/x) for x in ("tests/offline_support","src","."))
    with (folder/"pytest.log").open("w",encoding="utf8") as log:
        subprocess.run([sys.executable,"-B","-m","pytest","-p","no:cacheprovider","-o","addopts=","-q","--tb=short","--disable-warnings",*paths],
                        env=env,cwd=PROJECT_ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)


class Run:
    def __init__(self,args):
        self.args=args
        self.root=PROJECT_ROOT
        self.config=self.root/"configs/rev3.json"
        self.cfg,_=load_rev3(self.config)
        self.out=self.root/"runs/rev3"
        if self.cfg["study3"]["input"]["source"]=="seconds+lob":
            self.out=self.out/"measured_lob"
        self.reports=self.root/"reports"
        self.reports.mkdir(exist_ok=True)
        self.data=Path(args.data).resolve()
        self.cache=self.root/"data/cache"
        self.cache.mkdir(exist_ok=True,parents=True)
        self.weights=Path(args.weights).resolve()
        self.bert=self.weights/"huggingface/hub/models--ProsusAI--finbert/snapshots"/self.cfg["news"]["finbert_snapshot"]
        self.idx=clock(self.cfg)
        proof=self.root/"reports/01_trade_sequence.json"
        self.evidence=read(proof) if proof.exists() else None
        self.folds=list(split_folds(self.idx,self.cfg))
        self.eval_idx=np.concatenate([f.test for f in self.folds])
        if self.cfg["study3"]["input"]["source"]=="seconds+lob":
            self.cache=self.cache/"measured_lob"
            self.cache.mkdir(exist_ok=True)
            self.reports=self.reports/"measured_lob"
            self.reports.mkdir(exist_ok=True)
        self.graph=self.cache/"hypergraph_rev3"
        self.commit=read_git_state().label
        self.models={}
        self.results={}
        self.info={}

    def folder(self,i):
        return self.out/NAMES[i]

    def process(self,i):
        self.stage=i
        print(f"rev3 {i} {NAMES[i]} start",flush=True)
        self.work=self.folder(i)
        self.work.mkdir(exist_ok=True,parents=True)
        self.info={}
        self.results={}
        self.models={}
        self.log=self.work/"metrics.json"
        if i:
            prev=read(self.folder(i-1)/"metrics.json")
            if (not prev["passed"] or prev["config"]!=self.cfg["sha256"] or prev["commit"]!=self.commit
                or prev["data"]!=str(self.data)):
                raise RuntimeError("Previous stage not passed, or inputs changed")
        if i>=4 and self.commit.endswith("-dirty"):
            raise RuntimeError("commit code and decisions before opening test data")
        if self.log.exists() and read(self.log)["passed"] and i>=4:
            raise RuntimeError("completed stage locked; do not repeat holdout evaluation")
        self.start=time.monotonic()
        shutil.copyfile(self.config,self.work/"rev3.json")
        result=dict(stage=i,config=self.cfg["sha256"],commit=self.commit,data=str(self.data),
                    passed=False,detail=self.info,results=self.results)
        try:
            if i>=2:
                self.btc,self.close,self.volume,self.opened,_=hourly(self.data,self.cfg,self.evidence)
                if self.btc.close.isna().any():
                    raise ValueError("missing BTC hours")
            if i in (3,4,6,8,9):
                import torch
                device=self.cfg["device"]
                self.device=torch.device(("cuda" if torch.cuda.is_available() and torch.cuda.device_count()>0 else "cpu") if device=="auto" else device)
            getattr(self,"data_check" if i==1 else NAMES[i])()
            if i in STAGES:
                if not self.results:
                    raise RuntimeError("empty result")
                write_json(self.log,result)
                reasons=record(self.root,STAGES[i],self.results,self.cfg,self.log)
                if reasons:
                    raise RuntimeError("provisional only: "+str(reasons))
            result["passed"]=True
            print(f"rev3 {i} {NAMES[i]} passed",flush=True)
        except Exception as exc:
            result["error"]=str(exc)
            (self.work/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
            raise
        finally:
            result["elapsed_seconds"]=time.monotonic()-self.start
            write_json(self.log,result)
            ok=result["passed"]
            path=self.reports/f"{i:02d}_{NAMES[i]}.md"
            if self.cfg["study3"]["input"]["source"]=="seconds+lob":
                path=self.reports/f"lob_{i:02d}_{NAMES[i]}.md"
            evidence=self.log.relative_to(self.root).as_posix()
            text=(f"# 단계 {i} 보고\n\n- 실행 ID rev3/{NAMES[i]} / git {self.commit} / 설정 {result['config']}\n"
                  f"- 작업 및 산출물 {evidence}\n- 판정 {'통과' if ok else '미통과'} · {result.get('error','')}\n"
                  f"- 수치와 검사 증거 {evidence} SHA-256 {sha(self.log)}\n"
                  f"- 차이 및 사유 {self.info.get('notes','기본 설계 적용')}\n"
                  f"- 다음 단계 진행 {'예' if ok else '아니오'}\n")
            (self.work/"run.log").write_text(text,encoding="utf8")
            if i==5 and (self.reports/"05_daily.md").exists():
                text+="\n"+str(self.info)+"\n\n"+(self.reports/"05_daily.md").read_text("utf8")
            if i==9 and self.cfg["study3"]["input"]["source"]=="seconds":
                path=self.reports/"09_results.md"
                text+="\n통합 결과는 ledger/numbers_rev3.csv의 baselines 행과 reports/tables/에서 확인합니다.\n"
            path.write_text(text,encoding="utf8")

    def baseline(self):
        required="""data/binance_fetcher data/macro_fetcher data/news_fetcher data/temporal_guard
        study1/chart_renderer study1/encoders study1/regime_labeling study1/regime_classifier study1/ppo_expert
        study1/ensemble study2/causality study2/hypergraph study2/debate study2/llm_client study2/prompts
        study2/citation_verifier study3/teacher_signal study3/student_model study3/distillation data/lob_processor
        data/tardis_adapter eval/walk_forward eval/cost_model eval/backtester eval/metrics eval/significance
        eval/latency_benchmark baselines/models ledger""".split()
        self.info["missing"]=[f for f in required if not (self.root/"src/ts"/(f+".py")).is_file()]
        if self.info["missing"]:
            raise FileNotFoundError(self.info["missing"])
        checked=[]
        for line in (self.root/"reports/00_weights_sha256.txt").read_text().splitlines():
            digest,file=line.split("  ")
            if file.endswith(".bin"):
                continue
            if sha(self.weights/file)!=digest:
                raise ValueError("unrecognized weights: "+file)
            checked.append(file)
        self.info["weights"]=checked
        if len(self.folds)!=9 or len(self.eval_idx)!=19728:
            raise ValueError("revision clock differs from protocol")
        self.info["preregistration"]="docs/DECISIONS.md"
        text=(self.root/"docs/DECISIONS.md").read_text("utf8")
        if "REV3 사전등록" not in text:
            raise RuntimeError("no selection protocol")
        if not any(self.cfg["news"]["finbert_snapshot"] in x for x in checked):
            raise ValueError("unregistered FinBERT revision")
        run_tests(["tests"],self.work)
        if not (self.root/"reports/00_baseline_diff.md").exists():
            raise FileNotFoundError("baseline audit")
        provenance=self.root/"reports/00_weight_sources.json"
        if not provenance.is_file():
            raise ValueError("R8: document pre-2021-10 release evidence for both frozen weights")
        sources=read(provenance)
        for file in checked:
            item=sources[file]
            date=pd.to_datetime(item["release_date"],utc=True,errors="raise")
            if (not item["evidence"].strip() or item["sha256"]!=sha(self.weights/file)
                or pd.isna(date) or date>=pd.Timestamp("2021-10-01",tz="UTC")):
                raise ValueError("R8: unverified source "+file)
        from ts.rev3.provenance import compare_weights
        self.info["finbert_tensors"]=compare_weights(self.weights,sources)
        self.info["provenance"]=sources

    def data_check(self):
        row=inventory(self.data,self.cache,self.cfg,ingest=True,download=self.args.download,evidence=self.evidence)
        self.info.update(row)
        self.info["notes"]="R7에 따라 22개 무체결 시간을 거래 불가로 표시하고 직전 종가로 평가했다. 원본 결측은 그대로 보존한다."
        write_json(self.reports/"01_inventory.json",row)
        (self.reports/"01_data_quality.md").write_text(quality_md(row),encoding="utf8")
        if not row["passed"]:
            raise ValueError("missing observations; inspect 01_data_quality.md")

    def common(self):
        run_tests(["tests/test_rev3.py","tests/test_rev3_models.py"],self.work)
        metrics,bh_returns=performance(self.btc.iloc[self.eval_idx],np.ones(len(self.eval_idx)),self.cfg)
        self.info["buy_hold"]=metrics
        if round(metrics["sharpe"],2)!=.25:
            raise ValueError("B&H replication failed")
        self.results["BH/mean"]=metrics
        np.save(self.work/"BH_returns.npy",bh_returns)

    def news(self):
        from ts.data.news_embedding import encode_news
        news=news_rows(self.data)
        x,n=encode_news(news,self.idx,self.bert,self.cache/"news_emb.parquet",self.cfg["news"],self.device)
        if n.sum()!=len(news) or not np.isfinite(x).all():
            raise ValueError("invalid hourly news")
        self.info.update(shape=list(x.shape),count=int(n.sum()))

    def embeddings(self):
        frame=pd.read_parquet(self.cache/"news_emb.parquet")
        if not pd.DatetimeIndex(frame.time).equals(self.idx+pd.Timedelta(hours=1)):
            raise ValueError("news clock mismatch")
        return np.stack(frame.embedding)

    def file(self,stage,name,seed,f):
        return self.folder(stage)/f"{name}_s{seed}_f{f.number}.npz"

    def load(self,stage,name,seed,f):
        path=self.file(stage,name,seed,f)
        with np.load(path,allow_pickle=False) as obj:
            if str(obj["config"])!=self.cfg["sha256"] or str(obj["commit"])!=self.commit:
                raise ValueError(f"stale {path}")
            return {k:obj[k] for k in obj.files if k not in ("config","commit")}

    def save(self,name,run_seed,f,**data):
        path=self.file(self.stage,name,run_seed,f)
        tmp=path.with_suffix(".partial.npz")
        np.savez_compressed(tmp,config=self.cfg["sha256"],commit=self.commit,**data)
        tmp.replace(path)
        print(f"stage {self.stage} saved {path.name}",flush=True)

    def summarize(self,name,seeds,stage):
        series=[]
        for seed in seeds:
            batches=[self.load(stage,name,seed,f) for f in self.folds]
            w=np.concatenate([b["weights"] for b in batches])
            stats,returns=performance(self.btc.iloc[self.eval_idx],w,self.cfg)
            for k in ("f1","balanced_acc","auc","brier"):
                if k in batches[0]:
                    stats[k]=float(np.mean([b[k] for b in batches]))
            self.results[f"{name}/seed{seed}"]=stats
            np.save(self.work/f"{name}_s{seed}_returns.npy",returns)
            series.append(stats)
        for key,fn in (("mean",np.mean),("sd",np.std)):
            self.results[f"{name}/{key}"]={k:float(fn([s[k] for s in series])) for k in series[0]}

    def study1(self):
        from ts.study1.chart_renderer import CandlestickChartRenderer
        from ts.study1.encoders import TechnicalIndicatorCalculator
        from ts.rev3.studies import study1,positions
        import torch
        torch.hub.set_dir(str(self.weights/"torch/hub"))
        settings=self.cfg["study1"]
        tech=TechnicalIndicatorCalculator().compute(self.btc).to_numpy("float32")
        news=self.embeddings()
        charts=CandlestickChartRenderer().render_series_uint8(self.btc,mmap_path=self.work/"charts.uint8")
        for name,mode in settings["modes"].items():
            for seed in settings["seeds"]:
                for f in self.folds:
                    if self.file(4,name,seed,f).exists():
                        self.load(4,name,seed,f)
                        continue
                    start=time.monotonic()
                    out=study1(self.btc,charts,tech,news,f,mode,seed,self.cfg,self.device)
                    x=out["policy"]@self.cfg["trading"]["actions"]
                    self.save(name,seed,f,**out,**positions(f,self.btc,{0:x},self.cfg),
                              seconds=time.monotonic()-start)
                    if f.number==1:
                        self.info[f"{name}_{seed}_first_seconds"]=time.monotonic()-start
            self.summarize(name,settings["seeds"],4)
        self.info["notes"]="학습 구간 출력은 표본 내 추론. 선행 연구와의 원본 코드 대조는 별도 확인 필요."

    def hypergraph(self):
        from ts.study2.edge_rule import generate_days
        self.graph.mkdir(exist_ok=True,parents=True)
        rows=[]
        days=self.idx[self.folds[0].train[0]:].normalize().unique()
        generate_days(self.close,self.opened,self.cfg,self.graph,days)
        for day in days:
            path=self.graph/f"{day.date()}.npz"
            with np.load(path) as obj:
                if str(obj["config"])!=self.cfg["sha256"] or not np.allclose(obj["P"].sum(1),1):
                    raise ValueError(f"stale graph {day}")
                H=obj["H"][:,:-1]
                size=int(H[:,H[0]>0].sum())
                rows.append([str(day.date()),len(obj["edges"]),H.shape[1]+1,size,float(obj["seconds"])])
        daily_df=pd.DataFrame(rows,columns=["day","edges","hyperedges","btc_cluster","seconds"])
        daily_df.to_csv(self.work/"daily.csv",index=False)
        self.info.update(days=len(rows),sparse_ratio=float((daily_df.edges<2).mean()),
                         mean_seconds=float(daily_df.seconds.mean()),details="runs/rev3/hypergraph/daily.csv")
        (self.reports/"05_daily.md").write_text(daily_df.to_csv(index=False),encoding="utf8")

    def operators(self,f,mode,seed):
        from ts.study2.edge_rule import variant
        days,lookup=np.unique(self.idx[f.all].strftime("%Y-%m-%d"),return_inverse=True)
        ops=[]
        for date in days:
            with np.load(self.graph/f"{date}.npz") as z:
                if z["assets"].tolist()!=self.cfg["assets"] or str(z["config"])!=self.cfg["sha256"]:
                    raise ValueError("graph mismatch")
                ops.append(variant(z,mode,date,seed))
        return np.asarray(ops,dtype="float32")[lookup]

    def study2(self):
        import torch
        from ts.study2.labels import node_features
        from ts.rev3.studies import study2
        settings=self.cfg["study2"]
        x=node_features(self.close,self.volume,self.opened)
        news=self.embeddings()
        for name in settings["variants"]:
            for seed in settings["train"]["seeds"]:
                for f in self.folds:
                    if self.file(6,name,seed,f).exists():
                        self.load(6,name,seed,f)
                        continue
                    a=self.load(4,"1A",seed if seed in self.cfg["study1"]["seeds"] else 0,f)
                    out,state,inputs=study2(f,self.btc,x,self.operators(f,name,seed),news,a,name,seed,self.cfg,self.device)
                    path=self.file(6,name,seed,f)
                    if name!="XGBoost":
                        torch.save(state["weights"],path.with_suffix(".pt"))
                    else:
                        for k,m in enumerate(state[0]):
                            m.save_model(str(path.with_suffix(f".{k}.json")))
                        np.savez(path.with_suffix(".pca.npz"),mean=state[1].mean_,components=state[1].components_)
                    if name=="HGNN" and seed==0 and f.number==1:
                        np.savez(self.work/"latency.npz",*[v[:256] for v in inputs],k=out["kappa"])
                    self.save(name,seed,f,**out)
            self.summarize(name,settings["train"]["seeds"],6)

    def teacher(self):
        from ts.study3.teacher_signal import rev3_teacher
        for name in ("HGNN","XGBoost"):
            merged=[]
            for seed in self.cfg["study2"]["train"]["seeds"]:
                for f in self.folds:
                    out=self.load(6,name,seed,f)
                    if not np.array_equal(f.all,out["indices"]):
                        raise ValueError("misaligned teacher")
                    d=rev3_teacher(f,self.idx,seed,out["alpha"],out["q"],out["target"],
                                   self.cfg["trading"]["actions"],out.get("hidden"))
                    self.save(name,seed,f,**d)
                    merged.append(d)
            dest=self.folder(6)/("teacher_signals.npz" if name=="HGNN" else "xgb_signals.npz")
            np.savez_compressed(dest,**{k:np.concatenate([x[k] for x in merged]) for k in merged[0]})
            self.info[name]=dict(rows=sum(len(d["time"]) for d in merged),path=str(dest.relative_to(self.root)))

    def study3(self):
        import torch
        from ts.study3.distillation import ablations
        from ts.rev3.studies import study3
        inp=self.cfg["study3"]["input"]
        directory=self.cache/"seconds"/self.cfg["seconds"]["source"]
        start=self.folds[0].train[0]
        windows=np.empty((len(self.idx),inp["windows_per_bar"],6,inp["window"]),dtype=np.float32)
        windows[:start]=np.nan
        for month in months(self.cfg):
            with np.load(directory/f"{month}.npz") as pack:
                x=pack["windows"]
                if str(pack["config"])!=self.cfg["sha256"] or not np.isfinite(x).all():
                    raise ValueError("invalid seconds cache")
                windows[start:start+len(x)]=x
                start+=len(x)
        if start!=len(windows):
            raise ValueError("missing months")
        if inp["source"]=="seconds+lob":
            from ts.data.seconds_fetcher import measured_lob_windows
            from ts.data.seconds_fetcher import measured_folds
            self.folds,paths=measured_folds(self.data/"measured_lob",self.idx,self.folds)
            self.eval_idx=np.concatenate([f.test for f in self.folds])
            self.info["measured_test_utc"]=[str(self.idx[self.eval_idx[0]]),str(self.idx[self.eval_idx[-1]])]
            self.info["folds"]=[f.number for f in self.folds]
            full=np.memmap(self.work/"lob_input.f32",mode="w+",dtype="float32",
                           shape=(*windows.shape[:2],46,windows.shape[-1]))
            full[:,:,:6]=windows
            for file in paths:
                ids=np.flatnonzero(self.idx.strftime("%Y-%m")==file.stem)
                full[ids,:,6:]=measured_lob_windows(file,self.idx[ids]+pd.Timedelta(hours=1),inp)
            windows=full
            self.info["notes"]="실측 L2 병합. 초봉 단독 실험과 분리."

        seeds=self.cfg["study3"]["train"]["seeds"]
        for name,weights in ablations(self.cfg).items():
            for seed in seeds:
                for f in self.folds:
                    dest=self.file(8,name,seed,f)
                    if dest.exists():
                        self.load(8,name,seed,f)
                        continue
                    if name.startswith("sensitivity") and tuple(weights)==tuple(self.cfg["study3"]["loss"]["weights"]):
                        self.save(name,seed,f,**self.load(8,"S3",seed,f))
                        continue
                    source="XGBoost" if name=="XGB_policy" else "HGNN"
                    signal=self.load(7,source,seed,f)
                    out,model,history=study3(f,self.btc,windows,signal,name,seed,self.cfg,self.device)
                    torch.save(model.state_dict(),dest.with_suffix(".pt"))
                    write_json(dest.with_suffix(".json"),history)
                    if name=="S3" and seed==0 and f.number==1:
                        np.save(self.work/"latency.npy",windows[f.train[:256],0])
                    self.save(name,seed,f,**out)
            self.summarize(name,seeds,8)

    def evaluation(self):
        if self.cfg["study3"]["input"]["source"]=="seconds+lob":
            raise ValueError("supplement ends at stage 8; do not mix partial coverage with main results")
        from ts.rev3.studies import baseline
        from ts.study3.distillation import ablations
        from ts.eval.significance import ledoit_wolf_and_block_bootstrap_test
        from ts.rev3.timing import benchmark
        targets={}
        for stage,names,seeds in [(4,self.cfg["study1"]["modes"],self.cfg["study1"]["seeds"]),
            (6,self.cfg["study2"]["variants"],self.cfg["study2"]["train"]["seeds"]),
            (8,ablations(self.cfg),self.cfg["study3"]["train"]["seeds"])]:
            for name in names:
                targets[name]=[np.load(self.folder(stage)/f"{name}_s{seed}_returns.npy") for seed in seeds]
        seeds=self.cfg["study2"]["train"]["seeds"]
        for name in ("PPO","Static","Reptile"):
            for seed in seeds:
                for f in self.folds:
                    if self.file(9,name,seed,f).exists():
                        self.load(9,name,seed,f)
                        continue
                    data=self.load(4,"1A",seed if seed in self.cfg["study1"]["seeds"] else 0,f)
                    self.save(name,seed,f,**baseline(name,f,self.btc,data,seed,self.cfg,self.device))
            self.summarize(name,seeds,9)
            targets[name]=[np.load(self.work/f"{name}_s{s}_returns.npy") for s in seeds]
        targets["BH"]=[np.load(self.folder(2)/"BH_returns.npy")]
        from ts.rev3.studies import positions
        prices=self.btc.close
        for period in (24,72,168,720):
            for rule,signal in (("SMA",(prices>prices.rolling(period).mean()).astype(float)),
                                ("MOM",np.sign(prices.pct_change(period,fill_method=None)))):
                if not self.cfg["trading"]["allow_short"]:
                    signal=signal.clip(lower=0)
                weights=np.concatenate([positions(f,self.btc,{0:signal.to_numpy()[f.all]},self.cfg)["weights"]
                                        for f in self.folds])
                reference,_=performance(self.btc.iloc[self.eval_idx],weights,self.cfg)
                self.results[f"reference_{rule}{period}/mean"]=reference
        if self.cfg["eval"]["llm_reference_row"]:
            historical=self.data.parent/"runs/study2/metrics.json"
            payload=read(historical)
            self.info["historical_only"]={"source":str(historical),"sha256":sha(historical),
                "run_id":payload["run_id"],"bars":payload["n_bars_processed"],"model":payload["llm_model"]}
        cfg=self.cfg["eval"]
        for name,batch in targets.items():
            if name=="S3":
                continue
            test=ledoit_wolf_and_block_bootstrap_test(np.mean(targets["S3"],axis=0),np.mean(batch,axis=0),
                    name,block_size=cfg["block_size"],n_bootstrap=cfg["bootstrap"])
            self.results[f"{name}/vs_S3"]={k:float(getattr(test,k)) for k in
                                       ("delta_sr_ann","hac_p_value","bootstrap_p_value","ci95_delta_sr_low","ci95_delta_sr_high")}
        self.info["notes"]="S3과 각 비교 모델의 시드 평균 시간별 수익률을 짝지어 검정. 지연은 입력 준비 후 신경망 및 행동 산출 기준."
        self.info["hardware"],timing=benchmark(self)
        self.results.update(timing)
        if not self.info["hardware"]["cuda"]:
            self.info["gpu_status"]="GPU 미측정"
        self.results["graph/mean"]={"update_seconds":read(self.folder(5)/"metrics.json")["detail"]["mean_seconds"]}

    def publication(self):
        prior=read(self.folder(9)/"metrics.json")
        if prior["detail"].get("gpu_status"):
            raise RuntimeError("GPU latency missing; do not publish incomplete results")
        if self.cfg["study3"]["input"]["source"]=="seconds+lob":
            raise ValueError("separate supplementary results cannot be published as the main experiment")
        self.info["rows"]=render(self.root,self.cfg["sha256"],self.commit)
        shutil.copyfile(self.root/"docs/rev3_thesis.md", self.reports/"10_thesis_changes.md")
        if not self.info["rows"]:
            raise ValueError("no final numbers")


def main(default=None):
    p=argparse.ArgumentParser(description="Revision 3 gated research workflow")
    p.add_argument("--stage",type=int,choices=range(11),default=default)
    p.add_argument("--data",type=Path,default=PROJECT_ROOT/"data")
    p.add_argument("--weights",type=Path,default=Path.home()/".cache")
    p.add_argument("--inventory",action="store_true",help="independent read-only diagnostic of source data")
    p.add_argument("--download",action="store_true",help="stage 1 only, fetch public spot 1s zip + checksum")
    args=p.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
    runner=Run(args)
    if args.inventory:
        info=inventory(runner.data,runner.cache,runner.cfg,evidence=runner.evidence)
        write_json(runner.reports/"01_inventory.json",info)
        (runner.reports/"01_data_quality.md").write_text(quality_md(info),encoding="utf8")
        print("inventory only",len(info["missing_btc"]),"missing BTC bars")
        return
    count=9 if runner.cfg["study3"]["input"]["source"]=="seconds+lob" else 11
    for n in ([args.stage] if args.stage is not None else range(count)):
        log=runner.folder(n)/"metrics.json"
        if args.stage is None and log.exists() and read(log)["passed"]:
            if (read(log)["config"]!=runner.cfg["sha256"] or read(log)["commit"]!=runner.commit
                or read(log)["data"]!=str(runner.data)):
                raise RuntimeError("existing results belong to another revision")
            continue
        runner.process(n)
