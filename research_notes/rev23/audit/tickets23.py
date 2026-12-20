import sys
from pathlib import Path
def offline(event,args):
    if event.startswith('socket.') or event in ('urllib.Request','os.system','subprocess.Popen'):raise PermissionError(event)
sys.addaudithook(offline)
sys.path.append(str(Path('.venv/Lib/site-packages').resolve()))
import pyarrow.parquet as pq,pyarrow.csv as csv
from pyarrow import compute as pc
base=Path(__file__).parent
t=pq.read_table(base.parent/'results/blind/fills.parquet',use_threads=False)
csv.write_csv(t.filter(pc.is_in(t['arm'],value_set=__import__('pyarrow').array(['kd','direct']))),base/'tickets.csv')

