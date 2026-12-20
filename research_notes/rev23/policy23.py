from learn23 import *
import itertools,json
ARMS=LEARN+['rule','cash']
def signals(ix,u,ids):
    pred,rel,vol=predict(ix,u,ids)
    p=u['close']
    r=np.log(p[ids]/p[ids-336])
    breadth=np.median(np.log(p[ids]/p[ids-720]),1)
    market=np.median(np.log(p[ids]/p[ids-168]),1)
    liquid=(u['quote_volume'][ids]>500000)&(u['volume'][ids]>0)
    return pred,rel,vol,r,breadth,market,liquid
def policy(obs,arm,cfg):
    pred,rel,vol,r,breadth,market,liquid=obs
    floor,rvwt,gate=cfg
    if arm=='cash':return np.zeros_like(r,int),np.zeros_like(r)
    eligible=(market>-.04)&(breadth>gate)
    # Forecast heads are net AFTER round-trip costs. An extra reserve grows with volatility.
    Y=pred[arm] if arm!='rule' else np.zeros_like(pred['kd'])
    net=Y[:,:,:2];edge=Y[:,:,2:]
    reserve=floor+200*vol
    rating=net+.5*edge
    action=rating.argmax(2)
    chosen=lambda x:np.take_along_axis(x,action[:,:,None],axis=2)[:,:,0]
    score=chosen(net)
    merit=chosen(rating)+rvwt*rel
    allowed=(score>reserve)&(chosen(edge)>-10)&(merit>0)&(r>0)
    if arm=='rule':allowed=r>0;merit=r
    allowed&=liquid&eligible[:,None]&(vol<.125)
    # Maximum two symbols, exposure budget falls with realized volatility.
    rank=np.where(allowed,-merit,np.inf).argsort(1,kind='stable').argsort(1)
    return np.where(allowed&(rank<2),action+1,0),score
def simulate(ix,u,ids,assets,obs,arm,cfg,mode,detail=False):
    acts,scores=policy(obs,arm,cfg);begin=ids[0]+1
    budget=np.clip(175/np.maximum(obs[2],.02),1500,5000)
    eq=30000.;nav=np.full(len(ix)-begin,eq);pnl=np.zeros_like(scores);events=[];fills=[]
    last=np.full(len(assets),-99);hist=np.zeros(len(assets))
    for t,i in enumerate(ids):
        total=np.zeros(PERIOD)
        for j in np.flatnonzero(acts[t]):
            # No consecutive bets on one coin; 30-day crowding dampener uses only prior participation.
            if eq<10000 or t-last[j]<2:continue
            sym=assets[j];act=acts[t,j];last[j]=t
            amount=budget[t,j]/(1+.25*hist[j])
            path,paid,fee,impact,end,dust=trade(u,i,j,sym,act,amount,mode,fills if detail else None)
            total+=path;pnl[t,j]=path[-1]
            if detail:events.append([mode,arm,t,ix[i+1],sym,act,scores[t,j],amount,paid,fee,impact,dust,path[-1],end])
        nav[t*PERIOD:(t+1)*PERIOD]=eq+total;eq+=total[-1]
        hist=.9*hist+(last==t)
    nav[len(ids)*PERIOD:]=eq
    assert nav.min()>0 and abs(eq-30000-pnl.sum())<1e-6
    return nav,pnl,events,fills,acts,scores
def design_grid():
    if (P/'seal.json').exists():raise ValueError('locked')
    ix,u,_=data()
    ids=np.arange(ix.get_loc(pd.Timestamp('2021-10-01',tz='UTC'))-1,len(ix)-PERIOD,PERIOD)
    obs=signals(ix,u,ids);rows=[]
    for cfg in itertools.product([0,12,25],[0,30,-30],[-.04,0.]):
        for m in MODES:
            v,x,_,_,_,_=simulate(ix,u,ids,ASSETS,obs,'kd',cfg,m)
            y=x.sum(1);n=(y!=0).sum()
            share,eff,trim=b.spread(y)
            # Penalize concentration and downside in development, never select on test or kd-direct gap.
            obj=.5*y.sum()+.5*trim-.20*np.linalg.norm(y.clip(max=0))-max(0,35-n)*80
            rows.append([*cfg,m,n,y.sum(),share,eff,trim,obj])
    a=pd.DataFrame(rows,columns='floor relative_weight breadth mode cohorts net top effective trim5 utility'.split())
    cfg=a.groupby(['floor','relative_weight','breadth']).utility.min().idxmax()
    a.to_csv(R/'grid.csv',index=False)
    (P/'policy.json').write_text(json.dumps([float(c) for c in cfg]))
    print(cfg);print(a[a['mode']=='standard'].round(2).to_string(index=False))
if __name__=='__main__':design_grid()

