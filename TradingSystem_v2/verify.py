"""Read-only checks on the archived CSV files. Python 3.12 standard library only."""
import csv
from datetime import datetime, timedelta
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, stdev

ROOT=Path(__file__).resolve().parent
FIRST="2021-10-01"


def rows(key):
    with (ROOT/"results"/(key+".csv")).open(encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)


def same(a,b,tol=1e-6):
    if not isclose(float(a),float(b),abs_tol=tol,rel_tol=1e-7):
        raise ValueError(f"Mismatch {a} vs {b}")


def check():
    for row in rows("folds"):
        date=lambda k:datetime.fromisoformat(row[k])
        if not (date("train_last")+timedelta(hours=2)<date("val_start") and
                date("val_last")+timedelta(hours=2)<date("test_start")):
            raise ValueError("Boundary leakage")
    forecasts={r["utc"]:r for r in rows("forecasts") if r["utc"]>=FIRST}
    same(len(forecasts),19683)
    for r in forecasts.values():
        same(r["loss"],max(0,-float(r["r"])))
    for item in rows("mae"):
        if item["fold"]!="all":continue
        for k,y in (("alpha","r"),("risk","loss")):
            err=[1e4*(float(r[item["model"]+"_"+k])-float(r[y])) for r in forecasts.values()]
            same(mean(map(abs,err)),item[k+"_mae"])
            same(sqrt(mean(x*x for x in err)),item[k+"_rmse"])
    print("PASS - time boundaries and forecast errors")
    summary={(r["cost"],r["model"]):r for r in rows("performance")}
    for cost in ["fixed","dynamic","double"]:
        data=list(rows(cost))
        if [r["utc"] for r in data]!=list(forecasts):raise ValueError(cost)
        for name in data[0]:
            if name=="utc":continue
            record=summary[cost,name]
            equity=peak=1.
            drawdown=0.
            ret=[float(row[name]) for row in data]
            for value in ret:
                equity*=1+value
                peak=max(peak,equity)
                drawdown=min(drawdown,equity/peak-1)
            same(100*(equity-1),record["pnl_pct"])
            same(100*drawdown,record["mdd_pct"])
            if stdev(ret)>0:same(sqrt(8760)*mean(ret)/stdev(ret),record["sharpe"])
    print("PASS - cumulative returns, drawdown and Sharpe across",len(summary),"rows")
    weights={r["utc"]:float(r["Teacher"]) for r in rows("weights")}
    groups={}
    for row in rows("student_predictions"):
        same(row["teacher"],weights[row["utc"]])
        same(row["distance"],abs(float(row["teacher"])-float(row["w"])))
        groups.setdefault((row["arm"],row["seed"]),[]).append(row)
    same(len(groups),18)
    expected=sum(int(row["test"]) for row in rows("student_folds"))
    days={row["day"] for row in rows("lob_days")}
    if not expected or (len(days)==39 and all(day.endswith("-01") for day in days) and expected!=647):
        raise ValueError("Unexpected test coverage")
    reference=None
    for record in rows("student_scores"):
        samples=groups[record["arm"],record["seed"]]
        same(len(samples),expected)
        ticks={r["utc"] for r in samples}
        same(len(ticks),expected)
        same(record["n"],expected)
        if reference is not None and ticks!=reference:
            raise ValueError("Student clocks differ")
        reference=ticks
        same(mean(float(r["distance"]) for r in samples),record["teacher_mae"])
        same(mean(r["label"]==r["pred"] for r in samples),record["accuracy"])
    print("PASS - student alignment, allocation errors and accuracy")


if __name__=="__main__":
    import argparse
    import hashlib
    import json
    parser=argparse.ArgumentParser()
    parser.add_argument("--inputs",action="store_true",help="Verify private local inputs and demo artifacts")
    if parser.parse_args().inputs:
        files=json.loads((ROOT/"inputs.sha256.json").read_text())
        for path,digest in files.items():
            with (ROOT/path).open("rb") as stream:
                if hashlib.file_digest(stream,"sha256").hexdigest()!=digest:
                    raise ValueError("Input changed: "+path)
        print("PASS -",len(files),"input and demo file checksums")
    check()
