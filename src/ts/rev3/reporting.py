"""Numerical outputs use only finalized ledger entries. No model reruns."""
from pathlib import Path
import csv
import json
import math
from html import escape
from ts.ledger import NumberLedger,RunContext,LedgerEntry,read_git_state

LEDGER="ledger/numbers_rev3.csv"


def record(root,stage,results,cfg,log,partial=False):
    ctx=RunContext(stage,flags=dict(quick_verify=partial,reduced_training_budget=partial,
        llm_simulated=False,teacher_signals_present=True,lob_input_mode="seconds",
        finbert_offline_hash=False))
    extra=cfg["study3"]["input"]["source"]=="seconds+lob"
    ctx.flags.update(lob_input_mode=cfg["study3"]["input"]["source"],seconds_source=cfg["seconds"]["source"])
    book=NumberLedger(root/("ledger/numbers_rev3_lob.csv" if extra else LEDGER),ctx)
    book.provisional_path=book.ledger_path.with_name("provisional_rev3.csv")
    git=read_git_state(root)
    book._git_state=git
    reasons=book.reasons_not_final()
    entries=[]
    for name,values in results.items():
        for metric,x in values.items():
            if not math.isfinite(float(x)):
                raise ValueError(f"invalid result {name}/{metric}")
            entries.append(LedgerEntry(number_id="rev3/"+name+"/"+metric,table_ref=stage,
                metric_name=metric,value=float(x),formatted_value=f"{float(x):.8g}",unit="",
                config_sha256=cfg["sha256"],script_path="scripts/run_rev3.py",git_commit=git.label,
                run_log_path=str(log.relative_to(root)),run_stage=stage,
                run_flags=json.dumps(ctx.flags,sort_keys=True),provisional_reasons="; ".join(reasons)))
    book.upsert(entries,provisional=bool(reasons))
    return reasons


def render(root,expected_sha=None,expected_commit=None):
    rows=NumberLedger(root/LEDGER).read_all()
    if not rows:
        raise ValueError("empty final ledger")
    table=root/"reports/tables"
    figures=root/"reports/figures"
    for folder in (table,figures):
        folder.mkdir(parents=True,exist_ok=True)
    groups={}
    for key,row in sorted(rows.items()):
        if (not key.startswith("rev3/") or row["provisional_reasons"] or
            not row["git_commit"] or not row["config_sha256"] or
            (expected_sha and row["config_sha256"]!=expected_sha) or
            (expected_commit and row["git_commit"]!=expected_commit)):
            raise ValueError("mixed or unauditable ledger: "+key)
        groups.setdefault(row["table_ref"],[]).append(row)
    for stage,batch in groups.items():
        if stage not in ("wp0","study1","study2","study3","baselines"):
            raise ValueError("unknown stage")
        with (table/f"{stage}.csv").open("w",newline="",encoding="utf-8-sig") as stream:
            writer=csv.DictWriter(stream,fieldnames=batch[0].keys())
            writer.writeheader()
            writer.writerows(batch)
    for metric in ("sharpe","turnover","cash","mdd_pct","f1","auc","brier","mean_ms","p99_ms"):
        selected=[r for r in rows.values() if r["metric_name"]==metric and "/mean/" in r["number_id"]]
        if not selected:
            continue
        limit=max(1e-12,max(abs(float(r["value"])) for r in selected))
        svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{75+30*len(selected)}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="24" y="30" font-size="20">{metric}</text>']
        for i,row in enumerate(selected):
            k=escape(row["number_id"],quote=True)
            v=float(row["value"])
            width=v/limit*260
            y=55+30*i
            color="#187565" if v>=0 else "#b74332"
            svg.extend([f'<g data-id="{k}" data-value="{v}">',
                f'<text x="24" y="{y+6}">{k.split("/")[1]}</text>',
                f'<rect x="{560+min(0,width)}" y="{y-9}" width="{abs(width)}" height="18" fill="{color}"/>',
                f'<text x="835" y="{y+6}">{escape(row["formatted_value"])}</text></g>'])
        (figures/f"{metric}.svg").write_text("\n".join(svg+["</svg>"]),encoding="utf8")
    return len(rows)
