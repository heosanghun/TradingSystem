"""Offline, append-only forecast records. The local clock/log is not a third-party timestamp."""
from core import *
from feed import DIR,FIRST,H,update
from test_effect import evaluate
import argparse
DAY=24*H
BOOK=D/'forecasts'
LOCK=D/'lock.json'
def files():
    paths=[D/n for n in ['protocol.json','core.py','distill.py','feed.py','stream.py','test_effect.py']]
    paths+=[V5/'train.py',V5/'shared.py',PREV/'policy.py',PREV/'base.py',OUT/'fit.json']
    paths+=list(MODELS.glob('*.pt'))
    paths+=list(map(Path,json.loads((V5/'forward_lock.json').read_text())['files']))
    return {str(p):sha(p) for p in sorted(set(paths))}
def verify():
    must(json.loads(LOCK.read_text())['hashes']==files(),'Protocol/model/input hash change')
def archive():
    a=pd.concat([pd.read_parquet(p) for p in sorted(DIR.glob('*.parquet'))])
    checkbars(a)
    must(a.index[0]==FIRST and a.index[-1]+H<=pd.Timestamp.now(tz='UTC'),'Incomplete or future bars')
    return a
def digest(frame):
    v=hashlib.sha256(frame.index.as_unit('ns').asi8.tobytes())
    v.update(np.ascontiguousarray(frame[COLS].values,dtype='<f8').tobytes())
    return v.hexdigest()
def inputs(a,cut):
    _,later,prices=get_data()
    allbars=pd.concat([later[COLS],a[COLS]])
    checkbars(allbars)
    return design(allbars,cut),pd.concat([prices,a.close])
def record(book,a,x,day,values,now,lock):
    # At 23:00-23:59 UTC the latest input is the hour OPENED at 22:00.
    must(START<=day<END-DAY and day==day.floor('D'),'Outside scheduled decisions')
    must(day+23*H<=now<day+DAY,'Late or premature prediction')
    at=day+22*H
    must(at in x.index and at==a.index[-1],'Stale or contaminated input timestamp')
    must(set(values)==set(ARMS) and all(0<=v<=1 for v in values.values()),'Invalid risk estimates')
    book.mkdir(exist_ok=True)
    dest=book/(day.strftime('%Y-%m-%d')+'.json')
    data=dict(day=str(day),issued=str(now),last_input_open=str(at),outcome_from=str(day+DAY),
              prefix=digest(a),lock=lock,p=values)
    with dest.open('x',encoding='utf8') as fp:json.dump(data,fp,allow_nan=False,indent=2)
    return data
def read_book(book,a,lock):
    records=[]
    for item in sorted(book.glob('????-??-??.json')):
        r=json.loads(item.read_text())
        day=pd.Timestamp(item.stem,tz='UTC')
        at=day+22*H
        must(START<=day<END-DAY and pd.Timestamp(r['day'])==day and pd.Timestamp(r['last_input_open'])==at,'Invalid date')
        must(day+23*H<=pd.Timestamp(r['issued'])<day+DAY and pd.Timestamp(r['outcome_from'])==day+DAY,'Late record')
        must(r['lock']==lock and at in a.index and r['prefix']==digest(a.loc[:at]),'Revised price history or lock')
        records.append((day+23*H,r['p']))
    return pd.DataFrame([r[1] for r in records],index=pd.DatetimeIndex([r[0] for r in records]),columns=ARMS)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--pull',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2);verify();lock=sha(LOCK)
    if args.pull:update(DIR,pd.Timestamp.now(tz='UTC'))
    a=archive()
    cut=json.loads((OUT/'fit.json').read_text())['threshold']
    x,prices=inputs(a,cut)
    p=read_book(BOOK,a,lock)
    now=pd.Timestamp.now(tz='UTC');day=now.floor('D')
    if START<=day<END-DAY and now.hour==23 and day+23*H not in p.index:
        vals=predict(x.loc[[day+22*H]]).iloc[0].to_dict()
        record(BOOK,a,x,day,vals,pd.Timestamp.now(tz='UTC'),lock)
        p=read_book(BOOK,a,lock)
    expected=pd.date_range(START,END-2*DAY,freq='D')+23*H
    missed=expected[(expected+H<=now)&(~expected.isin(p.index))]
    matured=sum(t+25*H<=a.index[-1]+H for t in p.index)
    print('Forecasts locked',len(p),'of',len(expected),'completed outcomes',matured,'missed',len(missed),'last closed open',a.index[-1])
    if len(missed):print('Missing forecasts. No backfill or confirmatory claim permitted.')
    if now>=END:
        must(a.index[-1]==END-H and p.index.equals(expected),'Incomplete year or missed pre-outcome forecasts')
        must(not (OUT/'prospective'/'metrics.csv').exists(),'Results already issued')
        # Last target never executes and has no mature outcome in the window.
        p.loc[END-H]=p.iloc[-1]
        evaluate(prices,a.loc[START:],p,cut,OUT/'prospective')
    elif START<=day<END-DAY and now.hour==23:
        must(day+23*H in p.index,'No forecast written')
if __name__=='__main__': main()
