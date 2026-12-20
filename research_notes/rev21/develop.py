"""Exploration restricted to the published paper period, no confirmatory p-values."""
from run21 import *
if __name__=='__main__':
    if (H/'seal.json').exists():raise RuntimeError('sealed')
    ix,u=e.load_data('paper')
    s=signals(ix,u);rows=[]
    for rule in ['base','vol','follow','pullback','dip','breadth','slope','guard','breakout','long']:
        for amp in [.10,.25]:
            for arm in ('kd','direct'):
                a=one(ix,u,'paper','standard',s,arm,rule=rule,amplitude=amp)
                m=metrics(a['net'])
                print(rule,amp,arm,np.round(m,3),flush=True)
                rows.append([rule,amp,arm,*m])
    pd.DataFrame(rows,columns='rule amplitude arm cum cagr sharpe sortino mdd ex_top5 ex_top90'.split()).to_csv(R/'development.csv',index=False)

