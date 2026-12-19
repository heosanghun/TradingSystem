"""Check the reproducible revision directly from archived predictions. No exchange access."""
from pathlib import Path
import hashlib, ast, subprocess, json
import numpy as np
import pandas as pd
from timeline import FIRST, net, metrics, H, groups
from revision_alpha import banded, OUT

def continuous(root,start,end):
    days=pd.date_range(start,end,freq='D',inclusive='left').strftime('%Y-%m-%d')
    df=pd.DataFrame({'day':days})
    for k in ('book_snapshot_25','trades'):
        df[k]=[int((root/f'{k}_{d}_BTCUSDT.csv.gz').is_file()) for d in days]
    df['pair']=df.iloc[:,1:].min(axis=1)
    return df

def audit_parent():
    parent='e6132f090ce762fecec0045be9fbee58330629f1'
    rows=[]
    for p in sorted(Path('prior').glob('*.py')):
        if p.stem=='__init__':continue
        path=('src/ts/data/' if p.stem in ('lob_processor','temporal_guard') else 'src/ts/study1/')+p.name
        old=subprocess.check_output(['git','-C','..','show',parent+':'+path])
        def symbols(src):
            t=ast.parse(src)
            return {getattr(node,'name','')+'.'+f.name:ast.dump(f) for node in [t,*t.body] if isinstance(node,(ast.Module,ast.ClassDef))
                    for f in node.body if isinstance(f,ast.FunctionDef)}
        a,b=symbols(old),symbols(p.read_bytes())
        for f in sorted(a.keys()|b.keys()):
            rows.append([path,str(p.as_posix()),f.strip('.'),a.get(f)==b.get(f)])
    pd.DataFrame(rows,columns=['old','new','symbol','same_ast']).to_csv(OUT/'parent_functions.csv',index=False)

def verify():
    read=lambda name:pd.read_csv(OUT/(name+'.csv'),dtype={'arm':str,'fold':str})
    g=read('gates')
    log=read('training')
    assert len(log)==1620 and log.rollouts.eq(8).all() and log.groupby(['fold','arm','seed','regime']).expert.nunique().eq(5).all()
    assert len(g)==480 and np.allclose(g.bull+g.bear+g.flat,1)
    base=pd.read_csv('results/forecasts.csv',index_col='utc',parse_dates=True).loc[FIRST:]
    assert len(base)==19683 and base.index.is_unique
    prices=base.r.to_numpy()
    p=read('policies')
    for seed in (7,42,97):
        z=pd.concat([pd.read_csv(f,index_col='utc',parse_dates=True,dtype={'arm':str}) for f in sorted(OUT.glob(f'ppo_{seed}_*.csv.gz'))])
        for arm,f in z.groupby('arm'):
            assert f.index.equals(base.index)
            s=f[['u','d','s']].values
            v=f[['bull','bear','flat']].values
            assert np.allclose((s*v).sum(1),f.soft,atol=1e-7)
            for mode in ('soft','hard','argmax','adjusted'):
                signal=f.soft.to_numpy() if mode=='soft' else s[np.arange(len(f)),f[mode].values]
                w=(1+signal)/2
                idx=(p.arm==arm)&(p.seed==seed)&(p['mode']==mode)&(p.cost=='fixed')&(p.fold=='all')
                ret=net(f.index,prices,w,.0005)
                assert np.isclose(metrics(ret)['pnl_pct'],p.loc[idx,'pnl_pct'].item(),atol=1e-6)
    a=read('alpha')
    assert np.allclose(a.actual,prices*1e4)
    assert np.allclose(a.selected,[a[k].iat[i] for i,k in enumerate(a.choice)])
    for row in read('alpha_scores').query("fold=='all'").itertuples():
        assert np.isclose(row.mae,abs(a[row.model]-a.actual).mean())
    v=read('weights')
    for row in read('costs').query("cost=='fixed'").itertuples():
        w=v[row.model+str(row.band)].to_numpy()
        original=v[row.model+'0'].to_numpy()
        assert np.allclose(w,banded(base.index,original,row.band/100))
        assert np.isclose(metrics(net(base.index,prices,w,.0005))['pnl_pct'],row.pnl_pct)
    a=read('hourly_students')
    c=pd.read_csv('results/student_constant.csv',index_col='utc')
    assert len(a)==3882 and np.allclose(a['median'],c.allocation.loc[a.utc])
    for name,x in a.groupby('arm'):
        assert np.isclose(abs(x.w-x.teacher).mean(),read('students').set_index('arm').at[name,'mae'])
    print('PASS: 1620 experts, 48 policy paths, 11 alpha MAEs, 9 turnover paths, 3882 student predictions')

if __name__=='__main__':
    import sys
    if '--local' in sys.argv:
        audit_parent()
        continuous(Path('data/l2'),'2020-10-01','2024-01-01').to_csv(OUT/'coverage.csv',index=False)
    verify()
