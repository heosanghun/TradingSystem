"""Read-only gate on candidate promotion. This utility does not place any orders."""
from pathlib import Path
import hashlib,json,pandas as pd,numpy as np
D=Path(__file__).resolve().parent;R=D/'results'
def main():
    inputs=['design.json','base9.py','portfolio9.py','risk9.py','execution9.py','soft9.py','counterfactual9.py','sensitivity9.py','attribution9.py','depth9.py','reserve9.py','decision9.py']
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    plan=digest(D/'design.json')
    for name in ['portfolio_audit','risk_audit']:
        assert json.loads((R/(name+'.json')).read_text())['design']==plan
    tests=pd.read_csv(R/'risk_tests.csv')
    portfolio=pd.read_csv(R/'portfolio.csv')
    assert len(portfolio)==60 and len(tests)==30
    soft=pd.read_csv(R/'probability_only/tests.csv')
    assert len(soft)==60
    extras=pd.read_csv(R/'probability_only/sensitivity_100k.csv')
    checks={}
    for metric in ['sharpe','brier']:
        rows=tests[(tests.model=='full')&tests.control.isin(['hard','shuffle_all'])&(tests.metric==metric)]
        assert len(rows)==6
        checks['full_'+metric+'_30d']=bool(rows[rows.block==30].pass_test.all())
        checks['full_'+metric+'_all_blocks']=bool(rows.pass_test.all())
    a=pd.read_csv(R/'calibration_tests.csv')
    q=a[(a.model=='full')&(a.block==30)&a.control.isin(['hard','shuffle_all'])]
    assert len(q)==2
    checks['full_brier_after_calibration']=bool(q.pass_test.all())
    for tr in ['raw','calibrated']:
        v=extras[(extras['transform']==tr)&extras.control.isin(['hard','rotated','permuted','smooth'])]
        assert len(v)==4
        checks['risk_brier_100k_'+tr]=bool((v.holm20_bound<.05).all() and (v.low>0).all())
    paper=pd.read_csv(R/'portfolio_tests.csv')
    q=paper[(paper.block==30)&(paper.model=='S3')&paper.control.isin(['S0','S4'])]
    assert len(q)==4
    checks['S3_sharpe_both_periods']=bool(q.pass_test.all())
    metrics=['cum_return_pct','cagr_pct','sharpe','sortino','mdd_pct']
    for per in ['paper','extension']:
        subset=portfolio[portfolio.period==per]
        for m in ['primary','rev8']:
            cand=subset[(subset.model==m)&(subset.engine=='lag')].set_index('cost')
            prev=subset[(subset.model=='rev8')&(subset.engine==('prev' if m=='rev8' else 'lag'))].set_index('cost')
            assert len(cand)==len(prev)==3
            checks[per+'_'+m+'_all_metrics_all_costs']=bool((cand[metrics]>prev[metrics]).all().all())
            checks[per+'_'+m+'_concentration']=bool(cand.diversified.all())
    checks['reserve_eligible']=json.loads((R/'reserve_choice.json').read_text())['eligible']
    assert len(pd.read_csv(R/'deletions.csv'))==24
    report={'status':'research_only','autopromote':False,'new_model_meets_all_goals':all(checks.values()),'checks':checks}
    (R/'decision.json').write_text(json.dumps(report,indent=2))
    hashes={str(p.relative_to(D)):digest(p) for p in [*[D/n for n in inputs],*sorted(R.rglob('*'))] if p.is_file() and p.name!='manifest.json'}
    (R/'manifest.json').write_text(json.dumps(hashes,indent=2))
    print(json.dumps(report,indent=2),len(hashes),'files')
if __name__=='__main__':main()
