"""Read-only links to previous offline studies."""
from pathlib import Path
import sys,json,hashlib
D11=Path(__file__).resolve().parent
V10=D11.parent/'rev10'
R11=D11/'results'; R11.mkdir(exist_ok=True)
sys.path.insert(0,str(V10))
import student10 as stu
from student10 import *
from sources10 import signals, SYMS,alpha
from contrast10 import paired_daily
from execution9 import fee_at
import math
def check11():
    check()
    assert sha(D11/'protocol.json')==(D11/'protocol.sha256').read_text().strip()
    for name,digest in json.loads((V10/'results/manifest.json').read_text()).items():
        assert sha(V10/name)==digest,name
def digest11():
    return {p.name:sha(p) for p in sorted(D11.glob('*.py'))}
def load11():
    b,future,prices=get_data()
    f=b.loc['2021-10-01':]
    idx=pd.date_range('2021-10-01','2023-12-31 23:00',freq='h',tz='UTC')
    assert len(f)==19728 and f.index.equals(idx)
    return b,f,prices.loc[:f.index[-1]]
