"""Run local research scripts with Python network calls denied."""
from pathlib import Path
import sys,runpy
def deny(event,args):
    if event.startswith('socket.') and event not in ('socket.__new__',):raise PermissionError(event)
    if event in ('urllib.Request','os.system','subprocess.Popen'):raise PermissionError(event)
sys.addaudithook(deny)
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent))
name=sys.argv.pop(1)
if name not in ('freeze23','shadow23','quotes23','check23','review23','minutes23'):raise ValueError('unknown module')
runpy.run_path(str(base/(name+'.py')),run_name='__main__')


