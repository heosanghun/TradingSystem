from pathlib import Path
import hashlib, pandas as pd,numpy as np,math,json
H=Path(__file__).resolve().parent
old=H.parent/'rev18'
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
expected={}
for line in (old/'SHA256SUMS').read_text(encoding='utf-8-sig').splitlines():
    h,f=line.split('  ',1);assert digest(old/f)==h
    expected[f]=h
print('original verified',len(expected))
ls=[]
for f in sorted((H/'results').glob('*')):
    rel=f.relative_to(H).as_posix()
    ref=old/rel
    identical=digest(f)==digest(ref)
    if not identical:print('changed',rel)
    ls.append([rel,digest(f),digest(ref),identical])
pd.DataFrame(ls,columns=['file','new_sha256','old_sha256','same']).to_csv('match18.csv',index=False)
print('rerun',len(ls),'other files',set(p.name for p in (old/'results').glob('*'))-set(p.name for p in (H/'results').glob('*')))
print('all matches',sum(x[-1] for x in ls))
print('CAGR',[(y,100*math.expm1(math.log(1.893)/y)) for y in (2.17,26/12,2.25)],math.log(1.893)/math.log(1.342))
p=H.parents[1]/'data/cache/btcusdt_1h_20200801_20231231.parquet'
df=pd.read_parquet(p);t=df.loc['2021-10':'2023-12'];b=df.loc[:'2021-09']
a=None;prev=b.close.iloc[0]
for x in b.itertuples():
    tr=max(x.high-x.low,abs(x.high-prev),abs(x.low-prev))
    a=tr if a is None else (13*a+tr)/14
    prev=x.close
d=dict(source_sha256=digest(p),previous_atr=a,previous_volume=b.volume.iloc[-1],first=t.iloc[0][['open','high','low','close','volume']].to_dict(),last_close=t.close.iloc[-1])
Path('inputs.json').write_text(json.dumps(d,indent=2))
print(d)
for typ in ['standard','stress']:
    j=pd.read_parquet('results/paper_'+typ+'_1111_ledger.parquet')
    print((j.nav.diff()-j.directional_net-j.basis_net-j.funding).abs().max(),j[['basis_net','funding','directional_net']].sum().values)
print(pd.read_csv('results/tests.csv').query("holm36<0.05").to_string(index=False)[:500])
print('Mb',sum(f.stat().st_size for f in Path('results').glob('*'))/1e6)

