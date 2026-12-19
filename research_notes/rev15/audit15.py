from study15 import *
def verdict(name):
    path=OUT/name;rows={}
    m=pd.read_csv(path/'summary.csv')
    tests=pd.read_csv(path/'tests.csv')
    windows=pd.read_csv(path/'windows.csv')
    for mode in ['standard','stress']:
        t=tests.query('cost==@mode and treatment=="kd" and control in ["hard","shifted","permuted"] and block==30')
        f=m.query('cost==@mode').set_index('arm')
        w=windows.query('cost==@mode and arm=="kd"')
        metrics='cum_return_pct cagr_pct sharpe sortino mdd_pct'.split()
        diff=(f.loc['kd',metrics]-f.loc['parent',metrics]).astype(float)
        rows[mode]=dict(delta=diff.to_dict(),all5=bool((diff>0).all()),stat=bool(len(t)==6 and ((t.low>0)&(t.holm<.05)).all()),
                        win_count=int(w.diversified.sum()),windows=len(w),diverse=bool(len(w) and w.diversified.all()))
    rows['pass_all']=all(r['all5'] and r['stat'] and r['diverse'] for r in rows.values())
    (path/'verdict.json').write_text(json.dumps(rows,indent=2))
    return rows
def main():
    check();rows=[];group=[];trade=[]
    for name in ['paper','check','extra','proxy','nov']:
        ix,u=load_data(name)
        path=OUT/name
        if (path/'windows.csv').exists():verdict(name)
        for mode in ('standard','stress'):
            p=pd.read_parquet(path/(mode+'_net.parquet'))
            np.testing.assert_array_equal(p.parent,u[mode+'_net'])
            assert p.index.equals(ix)
            for cut in ([3660,11220,13452,19000] if name=='paper' else [len(ix)*2//3]):
                trunc={k:v[:cut] for k,v in u.items()}
                z=simulate(ix[:cut],trunc,policy15(ix[:cut],trunc,'kd',False),mode,terminal=False)
                np.testing.assert_array_equal(p.kd.values[:cut],z['net'])
                full=pd.read_parquet(path/(mode+'_kd_nav.parquet'))
                np.testing.assert_array_equal(full.target.values[:cut],z['target'])
                rows.append(dict(name=name,mode=mode,through=ix[cut-1],hours=cut,exact=True))
            # Common directional opportunity boundaries. Include following flat period and hedge PnL.
            flags=u[mode+'_parent']>0
            starts=np.flatnonzero(flags & ~np.r_[False,flags[:-1]])+1
            starts=starts[starts<len(ix)]
            bounds=np.unique(np.r_[0,starts,len(ix)])
            for ctl in ['hard','early','shifted','permuted']:
                gap=np.log1p(p.kd)-np.log1p(p[ctl])
                vals=[]
                for i,j in zip(bounds,bounds[1:]):
                    g=gap.iloc[i:j].sum()*100;vals.append(g)
                    group.append(dict(name=name,mode=mode,control=ctl,start=ix[i],end=ix[j-1],log_gap=g))
                assert abs(sum(vals)-gap.sum()*100)<1e-8
                val=np.array(vals);nz=val[abs(val)>1e-7]
                if len(nz)<19:
                    import itertools
                    dist=np.array(list(itertools.product([-1,1],repeat=len(nz))))@nz
                    ps=float(np.mean(abs(dist)>=abs(nz.sum())-1e-10))
                else:ps=None
                trade.append(dict(name=name,mode=mode,control=ctl,blocks=len(val),different=len(nz),wins=int((nz>0).sum()),log_gap=sum(vals),ex_best=sum(vals)-max(0,max(vals)),sign_p=ps))
    for file,x in [('prefix',rows),('blocks',group),('sign_flip',trade)]:
        pd.DataFrame(x).to_csv(OUT/(file+'.csv'),index=False)
    print('Passed',len(rows),'prefix checks')
if __name__=='__main__':main()
