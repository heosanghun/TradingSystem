"""Research acceptance tests. This file cannot deploy a strategy."""
from pathlib import Path
import hashlib,json,pandas as pd,numpy as np
P=Path(__file__).resolve().parent
R=P/'results'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    assert json.loads((P/'lock.json').read_text())['protocol']==sha(P/'protocol.json')
    for name,digest in json.loads((R/'model_hashes.json').read_text()).items():
        assert sha(R/'models'/name)==digest
    for name,digest in json.loads((R/'initial_digests.json').read_text()).items():
        assert sha(R/name)==digest
    allg=[]
    def check(topic,k,ok):
        allg.append(dict(topic=topic,check=k,passed=bool(ok)))
    econ=pd.read_csv(R/'economic.csv')
    tests=pd.read_csv(R/'tests.csv')
    panel=pd.read_csv(R/'secondary.csv')
    multi=pd.read_csv(R/'merged.csv')
    c=pd.read_csv(R/'cash.csv')
    assert len(econ)==12 and len(tests)==36 and len(panel)==24 and len(c)==4
    for cost in ['normal','stress']:
        table=econ[econ.scenario==cost].set_index('model')
        model=table.loc['kd']
        test=tests[(tests.cost==cost)&(tests.block==30)]
        assert len(test)==6
        check('student',cost+'_significant',test.pass_test.all())
        check('student',cost+'_drawdown',model.mdd_pct>=max(table.loc['plain','mdd_pct'],table.loc['hard','mdd_pct']))
        keys=['cum_return_pct','cagr_pct','sharpe','sortino','mdd_pct']
        check('student',cost+'_all5_vs_plain',(model[keys]>table.loc['plain',keys]).all())
        check('concentration',cost+'_BTC_groups',model.diversified)
        for win in ('short','long'):
            q=panel[(panel.cost==cost)&(panel.window==win)].set_index('arm')
            a=q.loc['secondary']
            k=cost+'_'+win
            check('sources',k+'_positive',a.cum_return_pct>0)
            check('sources',k+'_correlation',abs(a.corr_core)<.25)
            check('sources',k+'_alpha',a.low>0)
            v=q.loc['combined']
            check('concentration',k+'_calendar',v.top30_share<=40 and v.effective30>=4 and min(v.no30,v.no90,v.without_top_BTC)>0)
            s=multi[(multi.cost==cost)&(multi.window==win)].set_index('model').loc['combined']
            check('concentration',k+'_episodes',s.top_group<=40 and s.effective_groups>=4 and s.without_group>0)
    g=pd.DataFrame(allg)
    g.to_csv(R/'gates.csv',index=False)
    result=dict(criteria=g.groupby('topic').passed.all().to_dict(),adopt=bool(g.passed.all()),fresh_data=False,live=False)
    (R/'verdict.json').write_text(json.dumps(result,indent=2))
    hashes={str(f.relative_to(P)):sha(f) for f in sorted(P.rglob('*')) if f.is_file() and f.name!='manifest.json' and '__pycache__' not in f.parts}
    (R/'manifest.json').write_text(json.dumps(hashes,indent=2))
    print(result,len(hashes))
if __name__=='__main__':main()
