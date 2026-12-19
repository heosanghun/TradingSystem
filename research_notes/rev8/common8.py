from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
SEVEN=HERE.parent/'rev7'
sys.path.insert(0,str(SEVEN))
from engine import *
from tempered import target
RES=HERE/'results'
RES.mkdir(exist_ok=True)
def check7():
    lock=json.loads((SEVEN/'candidate.json').read_text(encoding='utf8'))
    for name,digest in lock['files'].items():require(sha(SEVEN/name)==digest,'changed rev7 '+name)
    require(sha(OUT/'pred.parquet')==lock['historical_predictions'],'changed predictions')
