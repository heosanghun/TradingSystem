from engine11 import *
def process(name):
    f,u=dataset(name)
    rows=[];path=R11/name
    panel={};held={}
    for mode in ('standard','stress','base'):
        for arm in [*ARMS,'plain','archive','only']:
            if mode=='base' and arm not in ('kd','archive','plain'):continue
            for sleeve in ([True] if arm=='only' else [False,True]):
                tag=mode+'_'+arm+('_mix' if sleeve else '')
                s=run(f,u,arm,sleeve,mode)
                if not sleeve and arm=='archive':
                    r0=engine9(f,u['tape'],pd.Series(u['archived'],index=f.index),mode)[0]
                    np.testing.assert_allclose(s['r'],r0,atol=1e-12,rtol=0)
                panel[tag]=s['r'];held[tag]=s['active']
                if arm in ('kd','archive','only') and mode!='base':
                    s['ledger'].to_csv(path/(tag+'_ledger.csv'),index=False)
                    if arm=='kd':s['dec'].to_csv(path/(tag+'_decisions.csv'),index=False)
                rows.append(dict(period=name,mode=mode,arm=arm,mix=sleeve,**stat(s['r']),**s['costs'],
                        **concentration(s['r'],f.index,episodes(s['active']),'')))
        print(name,mode,len(rows),flush=True)
    df=pd.DataFrame(rows);df.to_csv(path/'metrics.csv',index=False)
    pd.DataFrame(panel,index=f.index).to_parquet(path/'net.parquet')
    pd.DataFrame(held,index=f.index).to_parquet(path/'held.parquet')
    print(df.query('mode=="standard"')[['arm','mix','cum_return_pct','cagr_pct','sharpe','sortino','mdd_pct','effective_winners','top_share_pct','without_90d']].round(4).to_string(index=False))
def main():
    check11()
    (R11/'run_inputs.json').write_text(json.dumps(snapshot(),indent=2))
    for key in ['paper','check']:process(key)
if __name__=='__main__':main()
