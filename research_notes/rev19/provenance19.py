"""Extract source lines, never evaluate the legacy programs."""
import offline,subprocess,io,csv,ast,re,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H/'results'
base=H.parents[1].parent/'ESWARegime'
def get(commit,file):
    return subprocess.check_output(['git','-C',str(base),'show',commit+':dynamic_ensemble_rl_trading/'+file]).decode('utf-8-sig')
def main():
    files=['scripts/verify_paper_performance.py','scripts/train_and_verify.py','config/config.yaml','results/verification/paper_performance_table.csv']
    rec=[]
    for c in ['15f6891','54ed6d3','3f54d13','fae5dcc','32f9735']:
        a,b,d,t=[get(c,f) for f in files]
        tab=next(ast.literal_eval(x.value) for x in ast.parse(a).body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id',None)=='PAPER_PERFORMANCE')
        first=tab['Proposed Method']
        row=next(csv.DictReader(io.StringIO(t)))
        for field,v in zip(['sharpe_ratio','cumulative_return','cagr','max_drawdown','win_rate'],list(row.values())[1:]):
            assert abs(float(v)-first[field]*(1 if field=='sharpe_ratio' else 100))<1e-7
        for f,txt in zip(files,[a,b,d,t]):
            sig=hashlib.sha256(txt.encode()).hexdigest()
            for i,l in enumerate(txt.splitlines(),1):
                if (f==files[0] and (41<=i<=48 or any(k in l for k in ('args.paper_only','table.save_csv','PAPER_PERFORMANCE.items()','table = create_paper_based')))) or (f==files[1] and any(k in l for k in ('blend_bh','sharpe_cap','report_target','position_scale','invert_actions'))) or (f==files[2] and any(k in l for k in ('blend_buy_and_hold:', 'invert_actions:', 'position_scale:', 'sharpe_report_cap:', 'max_drawdown_report_target:'))) or (f==files[3] and i<3):
                    rec.append([c,f,sig,i,l.strip()])
    with (R/'eswa_git.csv').open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.writer(out);w.writerow(['commit','file','digest','line','source']);w.writerows(rec)
    print('Five snapshots. Static reference values match all five fields.')
if __name__=='__main__':main()

