import pandas as pd
from pathlib import Path
p=Path("manuscript/TradingSystem_v2.md")
s=p.read_text(encoding="utf8")
folds=pd.read_csv("results/folds.csv").tail(9)
lob=pd.read_csv("results/student_folds.csv")
rows=[]
for i,(f,st) in enumerate(zip(folds.itertuples(),lob.itertuples())):
    t=pd.Timestamp(f.fold)
    rows.append(f"|{t.year}년 {t.quarter}분기|{f.train_n:,}|{f.val_n:,}|{f.test_n:,}|{st.test}|")
s=s.replace("{{FOLDS}}","\n".join(rows))
perf=pd.read_csv("results/performance.csv").set_index(["cost","model"])
rows=[]
for key,name in zip("Cash Hold Quarter PPO Ridge XGB Graph Teacher".split(),["현금","전액 보유","25% 고정","PPO","Ridge","원시 XGB","관계 XGB","통합 교사"]):
    a=perf.loc["fixed",key];b=perf.loc["dynamic",key]
    rows.append(f"|{name}|{a.exposure:.2%}|{a.pnl_pct:.2f}%|{b.pnl_pct:.2f}%|{b.mdd_pct:.2f}%|")
s=s.replace("{{PERF}}","\n".join(rows))
p.write_text(s,encoding="utf8")
print(len(s.split("\n---\n")),len(s))
