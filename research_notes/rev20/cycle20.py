"""One bounded collection cycle. Fetch public data only, then launch the offline evaluator."""
from pathlib import Path
import os,sys,json,datetime as dt,subprocess,tempfile
import collect20 as c
H=c.H
def write_state(state):
    with tempfile.NamedTemporaryFile(dir=H,mode='w',encoding='utf-8',delete=False) as s:
        json.dump(state,s,indent=2)
    os.replace(s.name,H/'status.json')
    with (H/'cycles.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(state)+'\n')
def check_hashes(path,root):
    for name,h in json.loads(path.read_text()).items():
        if c.sha(root/name)!=h:raise ValueError('Changed frozen file '+name)
def cycle():
    if not __debug__:raise RuntimeError('Use Python without optimization')
    st=dict(time=c.utc().isoformat(),orders_enabled=False)
    try:
        check_hashes(H/'lock.json',H)
        check_hashes(H.parent/'rev19/freeze.json',H.parent/'rev19')
        check_hashes(H.parent/'rev17/lock17.json',H.parent/'rev17')
        begin=c.cfg['start'];end=c.cfg['end_exclusive']
        current=c.utc().strftime('%Y-%m')
        st.update(start=begin,end_exclusive=end)
        for p in sorted((H/'forward').glob('20??-??-??')):
            check_hashes(p/'outputs.json',p)
            for file,h in json.loads((p/'run.json').read_text())['archives'].items():
                if c.sha(c.PUB/file)!=h:raise ValueError('prior archive changed '+file)
        for i in range(-13,0):c.fetch('spot',c.month_add(begin[:7],i),True)
        m=begin[:7];complete=0
        while m<current and m<=end[:7]:
            st['attempt_month']=m
            for k in c.kinds:c.fetch(k,m)
            close=min(c.month_add(m,1)+'-01',end)
            out=H/'forward'/close
            if not out.exists():
                env=dict(os.environ,DOTNET_CLI_TELEMETRY_OPTOUT='1',VSCMD_SKIP_SENDTELEMETRY='1',OTEL_SDK_DISABLED='true',
                         DO_NOT_TRACK='1',HF_HUB_OFFLINE='1',PYTHONUTF8='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
                with (H/'simulator.log').open('a',encoding='utf-8') as log:
                    subprocess.run([sys.executable,'-B','-u',str(H/'forward20.py'),close],cwd=H,check=True,timeout=7200,env=env,stdout=log,stderr=subprocess.STDOUT)
            check_hashes(out/'outputs.json',out)
            complete+=1;st['through_exclusive']=close
            m=c.month_add(m,1)
        st.update(processed_months=complete,next_month=m if m<=end[:7] else None,
                  state='COMPLETE' if m>end[:7] else 'WAITING_CLOSED_MONTH',
                  input_files=len(list(c.PUB.glob('*.zip'))))
        write_state(st);print(json.dumps(st))
    except Exception as e:
        st.update(state='BLOCKED',error_type=type(e).__name__,error=str(e)[:220])
        write_state(st);raise
if __name__=='__main__':
    import msvcrt
    with (H/'cycle.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        cycle()

