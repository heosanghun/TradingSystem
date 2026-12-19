"""Post-study mechanism checks. No fixed path is traded or used in selecting models."""
from study15 import *
def run():
    check()
    ix,u=load_data('paper')
    p=OUT/'paper'
    rows=[]
    for origin in ['standard','stress']:
        table=pd.read_csv(p/(origin+'_kd_trace.csv')).set_index('i').accepted.to_dict()
        def fixed(i,x):return dict(student=table.get(i,0))
        for mode in ['standard','stress']:
            a=simulate(ix,u,fixed,mode,gate=False)
            if mode==origin:np.testing.assert_array_equal(a['net'],pd.read_parquet(p/(mode+'_net.parquet')).kd.values)
            rows.append(dict(accepted_from=origin,replayed=mode,**report(a)))
    df=pd.DataFrame(rows);df.to_csv(OUT/'cross_cost.csv',index=False)
    print(df.iloc[:,:4].to_string(index=False))
    for mode in ['standard','stress']:
        f=pd.read_parquet(p/(mode+'_net.parquet'))
        z=pd.DataFrame({col:100*(np.log1p(f.kd)-np.log1p(f[col])) for col in ['early','parent','hard','shifted','permuted']})
        z.resample('MS').sum().to_csv(OUT/(mode+'_monthly_log_gap.csv'))
    # Shared parent states, fixed 25-hour incremental rewards. Adjacent labels may overlap.
    with np.load(OUT/'target.npz') as f:X,L,branches=[f[k] for k in ['x','loc','branches']]
    rows=[];sched=keys(ix)
    reviews=set(pd.read_csv(p/'standard_kd_trace.csv').i)
    for j,i in enumerate(L):
        key=sched[i]
        if key=='off' or i not in reviews:continue
        for arm,m in model(key).items():
            a,g,prob,_,_,_=action(infer(m,X[j]))
            net=branches[:,j,a-1,0] if a else [0.,0.]
            rows.append(dict(hour=ix[i],arm=arm,action=a,forecast=g,win_score=prob,net_standard=net[0],net_stress=net[1]))
    pd.DataFrame(rows).to_csv(OUT/'shared_opportunities.csv',index=False)
if __name__=='__main__':run()
