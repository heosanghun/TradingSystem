from pathlib import Path
import hashlib,json,sys,importlib.metadata as md,zipfile
import pandas as pd,numpy as np
H=Path(__file__).resolve().parent; R=H/'results'; root=H.parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(name):return pd.read_csv(R/(name+'.csv'),dtype={'tag':str,'origin':str,'control':str})
sources=[root/rel for rel in ['src/ts/eval/backtester.py','src/ts/eval/cost_model.py','src/ts/eval/metrics.py','research_notes/rev8/results/scores.parquet','data/cache/btcusdt_1m_20200801_20231231.parquet','data/cache/p05_sources/BTCUSDT_1h.csv','research_notes/rev7/results/verified_tail.csv','research_notes/rev17/lock17.json','research_notes/rev12/results/folds.csv','research_notes/rev12/results/past_rate.json','research_notes/rev14/results/folds.csv']]
for d in (root,root.parent/'TradingSystem_final'):
    for rel in ['ledger/numbers.csv','runs/wp0/metrics.json','runs/baselines/metrics.json','runs/study3/metrics.json','runs/study3/student_oos_predictions.npz','runs/study3/student_oos_hidden.npz','runs/tables/chapter6_tables.md','data/cache/btcusdt_1h_20200801_20231231.parquet']:sources.append(d/rel)
for d in (root/'_gh_refs',root.parent/'Trading'):
    for p in ['CHANGELOG.md','doc/audit_paper_alignment_timeline.md','config/config.yaml','results/verification/paper_performance_table.csv','results/verification/paper_performance_report.txt']:
        f=d/'2_ESWARegime/dynamic_ensemble_rl_trading'/p
        if f.exists():sources.append(f)
for name in ['paper','check','extra']:
    sources.append(H.parent/'rev14/results'/f'{name}.npz')
    for mode in ['standard','stress']:sources.append(H.parent/'rev17/results'/name/f'{mode}_net.parquet')
pd.DataFrame([(str(p),digest(p)) for p in sources],columns=['path','sha256']).to_csv(R/'evidence.csv',index=False)
for row in load('loaded').itertuples():assert digest(Path(row.module))==row.sha256
for key,count in [('all',216),('tests',108),('attribution',48),('ledger_checks',24),('published_vs_logged',100),('matched_exit',4),('independent',14)]:
    assert len(load(key))==count,key
a=load('all')
for _,g in a.groupby(['sample','cost']):assert len(g.tag.unique())==36
assert load('ledger_checks').nav_error.max()<1e-5
assert len(load('tests').query('block==30 and holm36<.05'))==0
assert 'VERIFY OK' in (H/'verify.log').read_text(encoding='utf-8-sig')
(H/'environment.json').write_text(json.dumps(dict(python=sys.version,versions={x:md.version(x) for x in ('pandas','numpy','scipy','torch','pyarrow','scikit-learn')}),indent=2))
files=sorted([*H.glob('*.py'),H/'design.json',H/'design.sha256',H/'published.csv',H/'README.md',H/'environment.json',*R.glob('*.csv'),*R.glob('*.parquet')])
(H/'SHA256SUMS').write_text('\n'.join(digest(f)+'  '+str(f.relative_to(H).as_posix()) for f in files),encoding='utf-8')
files.append(H/'SHA256SUMS')
out=Path('C:/workspace')/'Rev18_재현코드_실험결과.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    for p in files:z.write(p,Path('rev18')/p.relative_to(H))
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    for p in files: assert z.read('rev18/'+p.relative_to(H).as_posix())==p.read_bytes()
doc=out.with_name('Rev18_논문재현_수익원분석.md')
doc.write_text((H/'README.md').read_text(encoding='utf-8-sig'),encoding='utf-8')
print(len(files),out.stat().st_size,doc.stat().st_size)
