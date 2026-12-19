from pathlib import Path
import sys,hashlib
import pandas as pd,numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'rev17'))
import btc17 as run
run.verify17()
original=run.R17
run.R17=H/'repeat17';run.R17.mkdir(exist_ok=True)
rows=[]
for name in ['paper','check','extra','proxy','nov']:
    run.evaluate(name)
    for f in sorted((run.R17/name).iterdir()):
        prior=original/name/f.name
        same=hashlib.sha256(f.read_bytes()).digest()==hashlib.sha256(prior.read_bytes()).digest()
        if not same:
            read=pd.read_parquet if f.suffix=='.parquet' else pd.read_csv
            assert f.suffix in ('.csv','.parquet')
            pd.testing.assert_frame_equal(read(prior),read(f),check_exact=True)
        rows.append([name,f.name,same,True])
    pd.DataFrame(rows,columns=['sample','file','bytes_equal','values_equal']).to_csv(H/'match17.csv',index=False)
print('Rev17 OK',len(rows))
