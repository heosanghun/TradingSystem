from special17 import *
def run():
    verify17();ix,c,q,v,_=read17()
    with np.load(ALT/'scores.npz') as f:
        scores=dict(f);loc=scores.pop('cohort')
    test=ix[loc[0]:];n=len(test);total=len(ASSETS)*5000.
    assert n==len(loc)*48 and np.all(np.diff(loc)==48)
    costs=[];ts=[];events=[];orders=[];win=[];byasset=[];calendar=[]
    for mode in ['standard','stress']:
        slip,rate=(.0003,.01) if mode=='standard' else (.0006,.005)
        for spacing in [1,5]:
            panel={};masks={};counts={}
            for arm in [*scores,'long']:
                nav=np.zeros(n);held=np.zeros(n,bool);active=np.zeros(len(loc),int)
                fees=impact=written=0.
                for j,symbol in enumerate(ASSETS):
                    cash=5000.;count=0
                    for k,i in enumerate(loc):
                        a=k*48
                        if k%spacing or (arm!='long' and scores[arm][k,j]<=0):
                            nav[a:a+48]+=cash;continue
                        before=cash;units=0.
                        def fill(h,side):
                            nonlocal units,cash,fees,impact
                            if min(v[h-2,j],q[h-2,j])<=0:return
                            ref=c[h-2,j]
                            request=min(rate*v[h-2,j],9000/ref,cash/(1.09*ref) if side>0 else units)
                            if min(q[h,j],v[h,j])<=0:return
                            amount=np.floor(min(request,rate*v[h,j])/STEP[j]+1e-8)*STEP[j]
                            mid=q[h,j]/v[h,j];px=mid*(1+side*slip)
                            if abs(px/ref-1)>.08 or px*amount<10:return
                            fee=amount*px*.001;cash-=side*amount*px+fee
                            units+=side*amount;fees+=fee;impact+=amount*mid*slip
                            assert cash>=-1e-6 and units>=-1e-7 and px*amount<=1e4
                            if arm in ['kd','hard','long']:
                                orders.append([mode,spacing,arm,symbol,k,h-2,h,side,request,amount,px,fee,amount*mid*slip,cash])
                        fill(i+2,1)
                        if not units:
                            nav[a:a+48]+=cash;continue
                        count+=1;active[k]+=1
                        nav[a:a+2]+=before
                        nav[a+2:a+26]+=cash+units*c[i+2:i+26,j];held[a+2:a+26]=True
                        for off in range(26,48):
                            fill(i+off,-1)
                            if units*c[i+off,j]<10:
                                written+=max(0.,units*c[i+off,j]);units=0.
                                nav[a+off:a+48]+=cash
                                break
                            nav[a+off]+=cash+units*c[i+off,j];held[a+off]=True
                        assert units==0,(symbol,ix[i],units)
                        events.append([mode,spacing,arm,symbol,k,i,i+off,cash-before])
                    byasset.append([mode,spacing,arm,symbol,count,cash-5000])
                assert (nav>0).all()
                panel[arm]=net=nav/np.r_[total,nav[:-1]]-1
                counts[arm]=active
                costs.append(dict(cost=mode,step=spacing,arm=arm,**metric(net),trades=active.sum(),dates=(active>0).sum(),fees=fees,impact=impact,dust=written))
                for w in windows(test,net,held):win.append(dict(cost=mode,step=spacing,arm=arm,**w))
            f=pd.DataFrame(panel,index=test);f.to_parquet(ALT/f'{mode}_{spacing}_net.parquet')
            ctrls=['hard','shifted','permuted','long']
            t=statistics(f,[('kd',ctrls),('kd',['teacher','pooled'])]);t['step']=spacing;t['cost']=mode;ts.append(t)
            group=np.log1p(f).groupby(np.arange(n)//48).sum()*100
            for k,h in enumerate(loc):
                if k%spacing:continue
                row=dict(cost=mode,step=spacing,time=ix[h],kd_trades=counts['kd'][k])
                for ctl in ctrls:row[ctl]=group.kd.iloc[k]-group[ctl].iloc[k]
                calendar.append(row)
            print(mode,spacing,flush=True)
    for name,x in [('summary',costs),('tests',pd.concat(ts)),('windows',win),('calendar',calendar)]:
        pd.DataFrame(x).to_csv(ALT/(name+'.csv'),index=False)
    for name,x,cols in [('episodes',events,'cost step arm symbol k signal exit pnl'),('orders',orders,'cost step arm symbol k signal fill side request amount px fee impact cash'),('asset',byasset,'cost step arm symbol trades pnl')]:
        a=pd.DataFrame(x,columns=cols.split())
        if name=='orders':
            assert (a.fill-a.signal==2).all()
            a['settled_at']=ix[a.fill]+pd.Timedelta(hours=1)
        if name=='episodes':
            assert (a.exit-a.signal<48).all()
            for (cost,step,arm),g in a.groupby(['cost','step','arm']):
                z=next(vv for vv in costs if vv['cost']==cost and vv['step']==step and vv['arm']==arm)
                assert abs(g.pnl.sum()/total*100-z['cum_return_pct'])<1e-7
        a.to_csv(ALT/(name+'.csv'),index=False)
if __name__=='__main__':run()
