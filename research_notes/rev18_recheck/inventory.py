from pathlib import Path
import sys,hashlib, json, re
import numpy as np,pandas as pd
H=Path(__file__).resolve().parent
root=H.parents[1]
base=root/'runs/baselines'
sys.path.insert(0,str(root/'src'))
from ts.baselines.selection_audit import intervals
def sha(x):
    a=np.asarray(x,dtype='<f8').round(12)
    assert np.isfinite(a).all()
    a[a==0]=0
    return hashlib.sha256(a.tobytes()).hexdigest()
p={};hist=[]
def record(name,f,k):
    x=pd.read_parquet(f)[k]
    if p: assert x.index.equals(p['P01'].index)
    if name in p:np.testing.assert_allclose(x,p[name],rtol=0,atol=1e-12);return
    p[name]=x;hist.append([name,str(f.relative_to(base)),k,sha(x)])
record('P01',base/'weekly_student/hourly_returns.parquet','weekly_student')
for f in sorted([*base.glob('*/paper_returns.parquet'),*base.glob('*/seed_42/P*_paper_returns.parquet')]):
    for k in pd.read_parquet(f):
        if re.fullmatch('P[0-9]{2}',k):record(k,f,k)
for f in sorted([*base.glob('momentum_condition/*seed42/paper_returns.parquet'),*base.glob('trend_entry/*seed42/paper_returns.parquet')]):
    k=f.parent.name.split('_')[0]
    if k=='P20' and '30d' not in f.parent.name:continue
    record(k,f,'student')
assert sorted(p)==[f'P{i:02}' for i in range(1,63)]
df=pd.DataFrame(hist,columns=['id','archive','field','sha12']).sort_values('id');df.to_csv('p_inventory.csv',index=False)
print(len(p),df.sha12.nunique(),len(p['P01']))
allp=pd.DataFrame(p).sort_index(axis=1);allp.to_parquet('p_paths.parquet')
source=json.loads((root/'review/results/selection_audit.json').read_text())['paper']
small=intervals(allp[['P28',*allp.columns[30:]]])
print(small)
for k in source:np.testing.assert_allclose(small[k],source[k],atol=1e-10,rtol=0)
out={'32':small}
if (allp.min()<0).all() and (allp.drop(columns='P28').sub(allp.P28,axis=0).abs().max()>0).all():
    out['62']=intervals(pd.concat([allp.P28.rename('comparison'),allp.drop(columns='P28')],axis=1))
    print('vs P28, 61 alternatives',out['62'])
Path('bands.json').write_text(json.dumps(out,indent=2))
r=H.parent/'rev7/results';book=[]
for file,fam in [('experiments',''),('clocks','clock_'),('exits','exit_'),('guard','guard_'),('mix','mix_'),('half','half_')]:
    a=pd.read_csv(r/(file+'.csv'));q=pd.read_parquet(r/('paper_'+fam+'returns.parquet'))
    assert set(a.model)==set(q)
    for k in q:book.append([file,k,sha(q[k])])
t=pd.DataFrame(book,columns=['family','name','sha12'])
print(t.groupby('family').size().to_dict(),t.name.nunique(),t.sha12.nunique())
t.to_csv('rev7_inventory.csv',index=False)
more=[]
for i,f,k in [(5,'metrics','model'),(6,'replay/metrics','model'),(8,'metrics','arm model'),(9,'portfolio','model'),(10,'factorial','model'),(11,'supplement','label'),(12,'metrics','model'),(13,'metrics','arm'),(14,'paper/metrics','arm'),(15,'ablation','arm'),(16,'sensitivity','arm weight case'),(17,'paper/summary','arm'),(18,'all','tag')]:
    x=pd.read_csv(H.parent/('rev'+str(i))/'results'/(f+'.csv'),dtype=str)
    ids=x[k.split()].fillna('-').agg('/'.join,axis=1)
    for val in sorted(set(ids)):more.append([i,f+'.csv',k,val,int((ids==val).sum())])
u=pd.DataFrame(more,columns=['rev','file','keys','config','rows'])
u.to_csv('other_inventory.csv',index=False)
print(u.groupby('rev').size().to_dict())

