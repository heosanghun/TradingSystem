import sys,json,hashlib,zipfile
from pathlib import Path
def offline(event,args):
 if event.startswith('socket.') or event in ('urllib.Request','os.system','subprocess.Popen'):raise PermissionError(event)
sys.addaudithook(offline)
import pandas as pd,numpy as np
A=Path(__file__).parent;P=A.parent;R=P/'results'
def check(file,base):
 d=json.loads(file.read_text())
 for n,h in d.items():assert hashlib.sha256((base/n).read_bytes()).hexdigest()==h,n
 return len(d)
print(check(P/'seal.json',P),check(R/'blind/receipts.json',R/'blind'))
q=[];freq=[];fac=[]
for name in ['dev','new','blind']:
 h=R/name;df=pd.read_csv(h/'portfolio.csv');s=pd.read_csv(h/'summary.csv')
 y=pd.read_csv(h/'cohorts.csv')
 for m in ['standard','stress']:
    a=df.loc[df['mode']==m].set_index('arm').drop(columns='mode')
    r=s.loc[s['mode']==m].set_index('arm')
    v=y.loc[y['mode']==m]
    assert (a.loc['kd']>a.loc['rev22']).all()
    for key in r.index:assert abs(r.loc[key,'net']-v[key].sum())<1e-5
    b=a.cum
    effects=[b.btc_change_only-b.rev22,b.direct-b.btc_change_only,b.kd-b.direct]
    assert abs(sum(effects)-(b.kd-b.rev22))<1e-8
    q.append([name,m,*effects,b.kd-b.rev22])
    for year,g in v.groupby(v.start.str[:4]):freq.append([name,m,year,g.kd.sum(),g.direct.sum(),g.delta.sum()])
    # Adjustment by two observed factors also applied to the difference, exploratory.
    with np.load(h/'paired.npz') as z:
        n=len(v)
        g=np.log1p(pd.read_csv(A/(name+'_btc.csv'))[m+'_kd'].to_numpy()[:n*72]).reshape(n,72).sum(1)
        X=np.stack([np.ones(n),g,z['market']],1)
        for arm in ['kd','direct','delta']:
            x=v[arm].to_numpy()/3
            w=np.linalg.lstsq(X,x,rcond=None)[0]
            B=np.linalg.inv(X.T@X)
            d=(x-X@w)*(X@B[:,0])
            se=np.sqrt(d@d+sum(2*(1-k/11)*d[k:]@d[:-k] for k in range(1,11)))
            if arm=='kd':assert abs(w[0]-pd.read_csv(h/'factor.csv').set_index('mode').loc[m,'intercept_bp'])<1e-7
            fac.append([name,m,arm,w[0],w[0]-1.96*se,w[0]+1.96*se])
for fname,data,labels in [('attribution',q,'window mode BTC_size direct_replacement selective_KD total_pp'),('years',freq,'window mode start_year kd direct increment'),('residuals',fac,'window mode arm alpha_bp lower upper')]:
 f=pd.DataFrame(data,columns=labels.split());f.to_csv(A/(fname+'.csv'),index=False)
 print(f[(f.window=='blind') | (fname=='attribution')].round(4).to_string(index=False))

