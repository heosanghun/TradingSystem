"""Offline, isolated replication using the validated daily recovery inventory."""
from pathlib import Path
import argparse, json, hashlib, os, shutil, sys, subprocess
import numpy as np
import pandas as pd
from local_input import ROOT


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def cached_feature(previous, name):
    """Reuse a deduplicated replay input only if its recorded digest still matches."""
    src = previous / "artifacts" / name
    original = ROOT / "artifacts" / name
    if src.is_file():
        if sha(src) != sha(original):
            raise ValueError("cached features differ " + name)
        return src
    manifest = previous / "artifacts" / "shared_features.sha256.json"
    if not manifest.is_file() or json.loads(manifest.read_text(encoding="utf-8")).get(name) != sha(original):
        raise ValueError("missing or changed shared feature " + name)
    return original


def stage_history(target):
    table = pd.read_csv(ROOT/"results/recovery/history_2020-10-01_2024-01-01.csv")
    if not table.day.is_unique or not table.originals_retained.eq(True).all():
        raise ValueError("missing originals or duplicated days")
    records = []
    for row in table.sort_values("day").itertuples():
        date = pd.Timestamp(row.day,tz="UTC")
        if not "2020-10-01" <= row.day < "2024-01-01" or date.strftime("%Y-%m-%d")!=row.day:
            raise ValueError(row.day)
        src = ROOT/"artifacts/recovery/historical"/(row.day+".npz")
        if sha(src)!=row.result_sha:
            raise ValueError("feature digest "+row.day)
        for kind, expected in [("book_snapshot_25",row.book_sha),("trades",row.trades_sha)]:
            if sha(ROOT/"data/l2"/f"{kind}_{row.day}_BTCUSDT.csv.gz")!=expected:
                raise ValueError("raw digest "+row.day)
        with np.load(src) as z:
            t = z["t"]
            if not (0 < len(t) == row.windows <= 240 and np.all(np.diff(t)>0)
                    and np.all((t>date.value//1000)&(t<=(date+pd.Timedelta(days=1)).value//1000))
                    and z["X"].shape==(len(t),40,100) and np.isfinite(z["X"]).all()
                    and (z["lag"]>0).all() and z["lag"].max()<=5000000):
                raise ValueError("invalid features "+row.day)
            records.append([row.day,len(t),int((t%3600000000==0).sum()),z["lag"].max()/1000,row.result_sha])
        shutil.copyfile(src,target/"artifacts"/src.name)
    pd.DataFrame(records,columns=["day","windows","hourly","max_lag_ms","sha256"]).to_csv(
        target/"results/lob_days.csv",index=False)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--rollouts",type=int,default=2)
    p.add_argument("--features-from",type=Path,help="Reuse only features checked against original and previous input hashes")
    args=p.parse_args()
    if not args.name.replace("_","").isalnum() or args.rollouts<1:
        raise ValueError("invalid run")
    target=ROOT/"artifacts"/"replays"/args.name
    target.mkdir(parents=True,exist_ok=False)
    for sub in ["data","results","artifacts"]:
        (target/sub).mkdir()
    print(target,flush=True)
    files=json.loads((ROOT/"inputs.sha256.json").read_text())
    for src in (ROOT/"data").glob("*.parquet"):
        digest=sha(src)
        if files["data/"+src.name]!=digest:
            raise ValueError(src)
        shutil.copyfile(src,target/"data"/src.name)
    stage_history(target)
    env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
             V2_ROLLOUTS=str(args.rollouts),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="4")
    source={str(f.relative_to(ROOT)):sha(f) for f in [*ROOT.glob("*.py"),*(ROOT/"prior").glob("*.py")]}
    (target/"run.json").write_text(json.dumps(dict(rollouts=args.rollouts,code=source,omp_threads=4,openblas_threads=1,
        inventory=sha(target/"results/lob_days.csv"),inputs=sha(ROOT/"inputs.sha256.json")),indent=2))
    stages=["encode","teacher","study1","policy","student","audit","revision_student"]
    if args.features_from:
        prev=args.features_from
        meta=json.loads((prev/"run.json").read_text())
        if meta["inputs"]!=sha(ROOT/"inputs.sha256.json") or any(
                meta["code"][k]!=source[k] for k in source if k=="encode.py" or k.startswith("prior")):
            raise ValueError("feature generation version differs")
        for name in ["chart.npy","tech.npy","news.npy"]:
            src=cached_feature(prev,name)
            shutil.copyfile(src,target/"artifacts"/name)
        shutil.copyfile(prev/"results/news.json",target/"results/news.json")
        stages.remove("encode")
    for stage in stages:
        print(stage,flush=True)
        with (target/(stage+".log")).open("wb") as log:
            subprocess.run([sys.executable,"-u",str(ROOT/(stage+".py"))],cwd=target,
                           env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    import verify
    verify.ROOT=target
    verify.check()
    (target/"validated.json").write_text(json.dumps({f.name:sha(f) for f in (target/"results").glob("*.csv")},indent=2))


if __name__=="__main__":
    main()
