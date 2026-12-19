"""Exploratory single-cash-account replay. BTC first; no sale of other assets to fund buys.
No new daily candle can enter a BTC decision until it closes. Report daily returns only.
"""
from sources10 import *
class Sleeve:
    def __init__(self,c,vol,sig,impact):
        self.c=c;self.vol=vol;self.sig=sig;self.impact=impact
        self.value=0.;self.cashflow=0.;self.lots=np.zeros(4,dtype=int)
        self.tick=np.array([.0001,.001,.1,.1]);self.ledger=[]
    def trade(self,day,cash,last):
        k=self.c.index.get_loc(day)
        price=self.c.values[k]; prior=self.c.values[k-1]
        if k==0:
            self.value=0.
            return cash
        # Fixed 200k maximum reference budget for desired purchases. Do not lever or short.
        goal=self.sig.values[k-1]*200000 if not last else np.zeros(4)
        ideal=np.floor(goal/prior/self.tick).astype(int)
        diff=ideal-self.lots
        diff[(goal>0)&(np.abs(diff)*self.tick*prior<10000)]=0
        for j in np.argsort(diff):
            if not diff[j]:continue
            sign=int(np.sign(diff[j]));tick=self.tick[j]
            px=price[j]*(1+sign*self.impact)
            want=min(abs(diff[j]),int(.001*self.vol.values[k-1,j]/prior[j]/tick))
            units=min(want,int(.001*self.vol.values[k,j]/px/tick),int(cash/(tick*px*1.001)) if sign>0 else int(self.lots[j]))
            if units*px*tick<10:continue
            cost=units*tick*px*.001
            flow=-sign*units*tick*px-cost
            self.cashflow+=flow;cash+=flow;self.lots[j]+=sign*units
            assert cash>=-1e-6 and self.lots.min()>=0
            self.ledger.append([self.c.index[k-1],day,SYMS[j],sign,units*tick,px,cost,units*tick*abs(px-price[j]),cash])
        self.value=(self.lots*self.tick)@price
        return cash
def single(frame,w,sleeve,obs=None,policy=None,impact=.0006,record=False,capital=1e6):
    """Trade after one hour. Decide only upon reviewing the updated funded portfolio."""
    idx=frame.index;price=frame.close.to_numpy();vol=frame.volume.to_numpy();base=w.to_numpy()
    assert idx.equals(w.index) and w.min()>=0 and w.max()<=1
    n=len(w);eq=np.ones(n)*capital;state=np.zeros((n,5));cash=capital;lots=0;avg=peak=0.;age=0
    actions=np.zeros(n);exposed=np.zeros(n,bool)
    fees=slip=0.;fraction=1.;next_review=0;logs=[];decisions=[];partial=0
    for i in range(n):
        c=price[i]
        if i:
            mark=price[i-1];v=cash+lots*1e-5*mark+sleeve.value
            order=actions[i-1] if i<n-1 else 0.
            delta=int(order*v/mark*1e5)-lots
            if (order==0 or lots*1e-5*mark<10 or abs(delta*1e-5*mark/v)>=.05) and abs(delta)*1e-5*mark>=10:
                sign=1 if delta>0 else -1
                # Reserve margin for a jump. Only realised fills are capped by the execution hour.
                amount=min(abs(delta),int(.025*vol[i-1]*1e5),int(1500000/mark*1e5))
                if sign>0:amount=min(amount,int(cash/(mark*1.002)*1e5))
                else:amount=min(amount,lots)
                fill=c*(1+sign*impact)
                k=min(amount,int(.025*vol[i]*1e5))
                if sign>0:k=min(k,int(cash/(fill*1.001)*1e5))
                if k*fill*1e-5>=10:
                    if k<abs(delta) and (abs(delta)-k)*mark*1e-5>=10:partial+=1
                    if sign>0:avg=(lots*avg+k*fill*1.001)/(lots+k)
                    cost=k*1e-5*fill*.001
                    cash-=sign*k*1e-5*fill+cost;lots+=sign*k
                    fees+=cost;slip+=k*1e-5*abs(fill-c)
                    assert cash>=-1e-7 and lots>=0
                    if record:logs.append([idx[i-1],idx[i],sign,amount,k,fill,cost,cash,lots])
        if idx[i].hour==23:cash=sleeve.trade(idx[i].normalize(),cash,i==n-1)
        eq[i]=cash+lots*1e-5*c+sleeve.value
        held=lots*1e-5*c>=10
        exposed[i]=held or sleeve.value>=10
        if not held:
            age=0;peak=avg=0.;fraction=1.;next_review=i+1
        else:
            age+=1;peak=max(peak,c)
            state[i]=[lots*1e-5*c/eq[i],np.log1p(age),np.log(c/avg),np.log(c/peak),base[i]]
        if base[i]<=0:
            fraction=1.;next_review=i+1
        elif held and policy is not None and i>=next_review and i<n-2:
            est,risk=policy(np.r_[obs[i],state[i]])
            # Positive expected AFTER-cost losses beyond 0.50%, increasing to 50% trim at 2.5%.
            fraction=1-float(np.clip((est-.005)/.04,0,.5))
            next_review=i+24
            decisions.append([idx[i],*state[i],est,risk,fraction])
        actions[i]=base[i]*fraction
    net=eq/np.r_[capital,eq[:-1]]-1
    logs=pd.DataFrame(logs,columns='signal_open fill_open side requested_lots filled_lots fill_price fee cash lots'.split())
    decisions=pd.DataFrame(decisions,columns='hour weight log_age pnl_log drawdown_log base estimated_loss risk retained'.split())
    if len(logs):
        assert ((logs.fill_open-logs.signal_open)==pd.Timedelta(hours=1)).all() and (logs.filled_lots<=logs.requested_lots).all()
        # At identical closes, BTC trades first and alt trades follow in ledger order.
        flows=[(r.fill_open,0,-r.side*r.filled_lots*1e-5*r.fill_price-r.fee,r.cash) for r in logs.itertuples()]
        flows.extend((z[1]+pd.Timedelta(hours=23),i+1,-z[3]*z[4]*z[5]-z[6],z[8]) for i,z in enumerate(sleeve.ledger))
        flows.sort()
        np.testing.assert_allclose(capital+np.cumsum([x[2] for x in flows]),[x[3] for x in flows],atol=1e-5,rtol=0)
        np.testing.assert_array_equal(logs.lots,(logs.side*logs.filled_lots).cumsum())
    assert ((actions>=0)&(actions<=base+1e-12)).all()
    return dict(r=net,groups=episodes(exposed),state=state,actions=actions,logs=logs,decisions=decisions,fees=fees,slip=slip,partial=partial,residual=lots*price[-1]*1e-5)


def main():
    check()
    b,f,p=get_data()
    c,vol=inputs();rule=signals(c,p.resample('D').last()).get('pullback')
    w=base(p,f)
    xx=hourly_features(pd.concat([b[kd.COLS],f[kd.COLS]])).loc[f.index].values
    pol=load_policy('kd')
    rows=[]
    for tag,end in [('long','2026-10'),('short','2024-07')]:
        frame=f.loc[:end];days=frame.index[frame.index.hour==0]
        for cost,impact in [('normal',.001),('stress',.002)]:
            series=pd.read_csv(OUT10/f'combined_{tag}_{cost}.csv',index_col=0,parse_dates=True)
            for name in ['control','cash']:
                sleeve=Sleeve(c.loc[days],vol.loc[days],rule.loc[days]*(name=='cash'),impact)
                s=single(frame,w.loc[frame.index],sleeve,xx[:len(frame)],pol,impact*.6,True)
                ret=daily(pd.Series(s['r'],index=frame.index))
                ledger=pd.DataFrame(sleeve.ledger,columns='signal_day fill_day symbol side qty price fee impact cash'.split())
                btc=s['logs']
                final=1e6+sleeve.cashflow-(btc.side*btc.filled_lots*1e-5*btc.fill_price+btc.fee).sum()+s['residual']+sleeve.value
                np.testing.assert_allclose(final,1e6*(1+ret).prod(),atol=1e-4,rtol=0)
                if name=='control':
                    np.testing.assert_allclose(ret,series.btc,atol=1e-12,rtol=0)
                    continue
                assert ((ledger.fill_day-ledger.signal_day)==pd.Timedelta(days=1)).all()
                ledger.to_csv(OUT10/f'cash_alt_{tag}_{cost}.csv',index=False)
                btc.to_csv(OUT10/f'cash_btc_{tag}_{cost}.csv',index=False)
                series['cash']=ret
                series.to_csv(OUT10/f'study_{tag}_{cost}.csv')
                g=concentration(s['r'],frame.index,s['groups'],'')
                rows.append(dict(window=tag,cost=cost,**daily_stats(ret),**tail(ret),effective_groups=g['effective_winners'],top_group=g['top_share_pct'],
                        without_group=g['without_cluster'],groups=g['clusters'],fees=s['fees']+ledger.fee.sum(),impact=s['slip']+ledger.impact.sum()))
    out=pd.DataFrame(rows);out.to_csv(OUT10/'cash.csv',index=False)
    print(out.round(5).to_string(index=False))
if __name__=='__main__':main()
