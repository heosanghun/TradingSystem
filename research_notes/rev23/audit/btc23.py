import sys
from pathlib import Path
def offline(event,args):
    if event.startswith('socket.') or event in ('urllib.Request','os.system','subprocess.Popen'):raise PermissionError(event)
sys.addaudithook(offline)
sys.path.append(str(Path('.venv/Lib/site-packages').resolve()))
import pyarrow.parquet as pq,pyarrow.csv as csv
from pyarrow import compute as pc
base=Path(__file__).parent
for name in ['dev','new','blind']:
    root=base.parent/'results'
    period='new' if name=='blind' else name
    csv.write_csv(pq.read_table(root/('btc_'+period)/'net.parquet',use_threads=False),base/(name+'_btc.csv'))
